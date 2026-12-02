#include "ergo_tokenizer.h"

#include "k3_json.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* UTF-8 for U+2581 LOWER ONE EIGHTH BLOCK ('▁'). */
static const uint8_t kSpaceMark[3] = {0xE2u, 0x96u, 0x81u};

static bool fail(char *error, size_t size, const char *format, ...)
{
    if (error != NULL && size > 0u) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, size, format, args);
        va_end(args);
    }
    return false;
}

static uint64_t fnv1a(const uint8_t *data, size_t len)
{
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0u; i < len; i++) {
        h ^= data[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t mix64(uint64_t x)
{
    x ^= x >> 30u;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27u;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31u;
    return x;
}

typedef struct {
    uint32_t offset;
    uint32_t length;
    uint32_t id;
    uint8_t  occupied;
} vocab_slot;

typedef struct {
    uint64_t key; /* ((uint64_t)left << 32) | right */
    uint32_t rank;
    uint32_t merged_id;
    uint8_t  occupied;
} merge_slot;

typedef struct {
    uint32_t raw_offset;
    uint32_t raw_len;
    uint32_t dec_offset;
    uint32_t dec_len;
    uint8_t  is_special;
    uint8_t  is_byte_fallback;
    uint8_t  byte_value;
    uint8_t  present;
} piece_info;

typedef struct {
    int32_t  child[256];
    int32_t  token_id; /* -1 if non-terminal */
} trie_node;

struct ergo_tokenizer {
    uint32_t    vocab_size;

    uint8_t    *raw_arena;
    size_t      raw_arena_used;
    size_t      raw_arena_cap;

    uint8_t    *dec_arena;
    size_t      dec_arena_used;
    size_t      dec_arena_cap;

    piece_info *pieces; /* length vocab_size */

    vocab_slot *vocab_table;
    size_t      vocab_mask;

    merge_slot *merge_table;
    size_t      merge_mask;

    trie_node  *added_trie; /* non-special normalized=true added tokens */
    size_t      trie_count;
    size_t      trie_cap;

    uint32_t    byte_token_ids[256];
    bool        has_byte_fallback;
    uint32_t    unk_id;
};

static bool arena_append(uint8_t **arena, size_t *used, size_t *cap,
                         const uint8_t *data, size_t len, uint32_t *offset_out)
{
    if (*used + len + 1u > *cap) {
        size_t next = *cap ? *cap * 2u : 4096u;
        while (next < *used + len + 1u) {
            next *= 2u;
        }
        uint8_t *grown = realloc(*arena, next);
        if (grown == NULL) {
            return false;
        }
        *arena = grown;
        *cap = next;
    }
    *offset_out = (uint32_t)*used;
    if (len > 0u) {
        memcpy(*arena + *used, data, len);
    }
    (*arena)[*used + len] = 0u;
    *used += len + 1u;
    return true;
}

static bool vocab_insert(ergo_tokenizer *tok, uint32_t raw_offset,
                         uint32_t raw_len, uint32_t id)
{
    const uint8_t *key = tok->raw_arena + raw_offset;
    size_t idx = (size_t)fnv1a(key, raw_len) & tok->vocab_mask;
    while (tok->vocab_table[idx].occupied) {
        const vocab_slot *s = &tok->vocab_table[idx];
        if (s->length == raw_len &&
            memcmp(tok->raw_arena + s->offset, key, raw_len) == 0) {
            return false; /* duplicate */
        }
        idx = (idx + 1u) & tok->vocab_mask;
    }
    tok->vocab_table[idx].offset = raw_offset;
    tok->vocab_table[idx].length = raw_len;
    tok->vocab_table[idx].id = id;
    tok->vocab_table[idx].occupied = 1u;
    return true;
}

static bool vocab_lookup(const ergo_tokenizer *tok, const uint8_t *key,
                         size_t len, uint32_t *id_out)
{
    size_t idx = (size_t)fnv1a(key, len) & tok->vocab_mask;
    while (tok->vocab_table[idx].occupied) {
        const vocab_slot *s = &tok->vocab_table[idx];
        if (s->length == len &&
            memcmp(tok->raw_arena + s->offset, key, len) == 0) {
            *id_out = s->id;
            return true;
        }
        idx = (idx + 1u) & tok->vocab_mask;
    }
    return false;
}

static bool merge_insert(ergo_tokenizer *tok, uint32_t left, uint32_t right,
                         uint32_t rank, uint32_t merged_id)
{
    const uint64_t key = ((uint64_t)left << 32u) | right;
    size_t idx = (size_t)mix64(key) & tok->merge_mask;
    while (tok->merge_table[idx].occupied) {
        if (tok->merge_table[idx].key == key) {
            return false;
        }
        idx = (idx + 1u) & tok->merge_mask;
    }
    tok->merge_table[idx].key = key;
    tok->merge_table[idx].rank = rank;
    tok->merge_table[idx].merged_id = merged_id;
    tok->merge_table[idx].occupied = 1u;
    return true;
}

static bool merge_lookup(const ergo_tokenizer *tok, uint32_t left,
                         uint32_t right, uint32_t *rank_out,
                         uint32_t *merged_out)
{
    if (tok->merge_table == NULL) {
        return false;
    }
    const uint64_t key = ((uint64_t)left << 32u) | right;
    size_t idx = (size_t)mix64(key) & tok->merge_mask;
    while (tok->merge_table[idx].occupied) {
        if (tok->merge_table[idx].key == key) {
            *rank_out = tok->merge_table[idx].rank;
            *merged_out = tok->merge_table[idx].merged_id;
            return true;
        }
        idx = (idx + 1u) & tok->merge_mask;
    }
    return false;
}

static int32_t trie_alloc_node(ergo_tokenizer *tok)
{
    if (tok->trie_count == tok->trie_cap) {
        const size_t next = tok->trie_cap ? tok->trie_cap * 2u : 256u;
        trie_node *grown = realloc(tok->added_trie, next * sizeof *grown);
        if (grown == NULL) {
            return -1;
        }
        tok->added_trie = grown;
        tok->trie_cap = next;
    }
    const int32_t idx = (int32_t)tok->trie_count++;
    for (int i = 0; i < 256; i++) {
        tok->added_trie[idx].child[i] = -1;
    }
    tok->added_trie[idx].token_id = -1;
    return idx;
}

static bool trie_insert(ergo_tokenizer *tok, const uint8_t *bytes, size_t len,
                        uint32_t id)
{
    if (tok->trie_count == 0u && trie_alloc_node(tok) < 0) {
        return false;
    }
    int32_t cur = 0;
    for (size_t i = 0u; i < len; i++) {
        const uint8_t b = bytes[i];
        int32_t nxt = tok->added_trie[cur].child[b];
        if (nxt < 0) {
            nxt = trie_alloc_node(tok);
            if (nxt < 0) {
                return false;
            }
            tok->added_trie[cur].child[b] = nxt;
        }
        cur = nxt;
    }
    tok->added_trie[cur].token_id = (int32_t)id;
    return true;
}

static bool parse_byte_fallback_name(const char *s, size_t len, uint8_t *out)
{
    if (len != 6u || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') {
        return false;
    }
    uint8_t v = 0u;
    for (int i = 3; i < 5; i++) {
        const char c = s[i];
        uint8_t nib = 0u;
        if (c >= '0' && c <= '9') {
            nib = (uint8_t)(c - '0');
        } else if (c >= 'A' && c <= 'F') {
            nib = (uint8_t)(10 + c - 'A');
        } else if (c >= 'a' && c <= 'f') {
            nib = (uint8_t)(10 + c - 'a');
        } else {
            return false;
        }
        v = (uint8_t)((v << 4u) | nib);
    }
    *out = v;
    return true;
}

static size_t next_pow2(size_t n)
{
    size_t p = 64u;
    while (p < n) {
        p <<= 1u;
    }
    return p;
}

static bool decode_piece_bytes(const uint8_t *raw, size_t raw_len,
                               uint8_t **out, size_t *out_len)
{
    /* Replace every 3-byte UTF-8 '▁' (0xE2 0x96 0x81) with 1-byte ' '. */
    uint8_t *buf = malloc(raw_len + 1u);
    if (buf == NULL) {
        return false;
    }
    size_t w = 0u;
    for (size_t i = 0u; i < raw_len;) {
        if (i + 3u <= raw_len && raw[i] == kSpaceMark[0] &&
            raw[i + 1u] == kSpaceMark[1] && raw[i + 2u] == kSpaceMark[2]) {
            buf[w++] = (uint8_t)' ';
            i += 3u;
        } else {
            buf[w++] = raw[i++];
        }
    }
    buf[w] = 0u;
    *out = buf;
    *out_len = w;
    return true;
}

void ergo_tokenizer_destroy(ergo_tokenizer *tok)
{
    if (tok == NULL) {
        return;
    }
    free(tok->raw_arena);
    free(tok->dec_arena);
    free(tok->pieces);
    free(tok->vocab_table);
    free(tok->merge_table);
    free(tok->added_trie);
    free(tok);
}

void ergo_token_buffer_free(ergo_token_buffer *buf)
{
    if (buf != NULL) {
        free(buf->ids);
        buf->ids = NULL;
        buf->count = 0u;
        buf->capacity = 0u;
    }
}

bool ergo_token_buffer_push(ergo_token_buffer *buf, uint32_t id)
{
    if (buf == NULL) {
        return false;
    }
    if (buf->count == buf->capacity) {
        const size_t next = buf->capacity ? buf->capacity * 2u : 64u;
        uint32_t *grown = realloc(buf->ids, next * sizeof *grown);
        if (grown == NULL) {
            return false;
        }
        buf->ids = grown;
        buf->capacity = next;
    }
    buf->ids[buf->count++] = id;
    return true;
}

uint32_t ergo_tokenizer_vocab_size(const ergo_tokenizer *tok)
{
    return tok != NULL ? tok->vocab_size : 0u;
}

static bool token_is(const k3_json_document *doc, int32_t tok, k3_json_type t)
{
    return tok >= 0 && (size_t)tok < doc->token_count &&
           doc->tokens[tok].type == t;
}

bool ergo_tokenizer_create_json(ergo_tokenizer **out, const char *json,
                                size_t json_size, bool strict_ergo,
                                char *error, size_t error_size)
{
    if (out != NULL) {
        *out = NULL;
    }
    if (out == NULL || json == NULL) {
        return fail(error, error_size, "invalid tokenizer arguments");
    }

    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, json, json_size, error, error_size)) {
        return false;
    }

    ergo_tokenizer *tok = calloc(1u, sizeof *tok);
    if (tok == NULL) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "out of memory allocating tokenizer");
    }

    bool ok = false;
    const int32_t model = k3_json_object_get(&doc, doc.root, "model");
    const int32_t vocab = token_is(&doc, model, K3_JSON_OBJECT)
                              ? k3_json_object_get(&doc, model, "vocab")
                              : -1;
    const int32_t merges = token_is(&doc, model, K3_JSON_OBJECT)
                               ? k3_json_object_get(&doc, model, "merges")
                               : -1;
    const int32_t added = k3_json_object_get(&doc, doc.root, "added_tokens");

    if (!token_is(&doc, doc.root, K3_JSON_OBJECT) ||
        !token_is(&doc, model, K3_JSON_OBJECT) ||
        !token_is(&doc, vocab, K3_JSON_OBJECT) ||
        !token_is(&doc, merges, K3_JSON_ARRAY)) {
        fail(error, error_size, "tokenizer.json missing model.vocab or model.merges");
        goto done;
    }

    const int32_t model_type = k3_json_object_get(&doc, model, "type");
    if (!token_is(&doc, model_type, K3_JSON_STRING) ||
        !k3_json_string_equal(&doc, model_type, "BPE")) {
        fail(error, error_size, "tokenizer model.type must be BPE");
        goto done;
    }

    bool byte_fallback = false;
    const int32_t bf_tok = k3_json_object_get(&doc, model, "byte_fallback");
    if (bf_tok >= 0 && !k3_json_bool(&doc, bf_tok, &byte_fallback)) {
        fail(error, error_size, "tokenizer byte_fallback must be boolean");
        goto done;
    }
    tok->has_byte_fallback = byte_fallback;

    /* Verify normalizer is Replace(" " -> "▁") when present in strict mode. */
    if (strict_ergo) {
        const int32_t norm = k3_json_object_get(&doc, doc.root, "normalizer");
        const int32_t pre = k3_json_object_get(&doc, doc.root, "pre_tokenizer");
        if (!token_is(&doc, norm, K3_JSON_OBJECT) ||
            !k3_json_string_equal(&doc, k3_json_object_get(&doc, norm, "type"), "Replace") ||
            !k3_json_string_equal(&doc, k3_json_object_get(&doc, norm, "content"), "\xe2\x96\x81") ||
            !token_is(&doc, pre, K3_JSON_NULL)) {
            fail(error, error_size, "unexpected tokenizer normalizer or pre_tokenizer");
            goto done;
        }
    }

    const size_t vcount = doc.tokens[vocab].size;
    if (vcount == 0u || (strict_ergo && vcount != ERGO_TOKEN_VOCAB_SIZE)) {
        fail(error, error_size, "tokenizer vocab size %zu, expected %u",
             vcount, ERGO_TOKEN_VOCAB_SIZE);
        goto done;
    }
    tok->vocab_size = (uint32_t)vcount;
    tok->pieces = calloc(vcount, sizeof *tok->pieces);
    const size_t vslots = next_pow2(vcount * 2u);
    tok->vocab_table = calloc(vslots, sizeof *tok->vocab_table);
    tok->vocab_mask = vslots - 1u;
    if (tok->pieces == NULL || tok->vocab_table == NULL) {
        fail(error, error_size, "out of memory allocating vocab tables");
        goto done;
    }

    /* Populate vocab. */
    size_t bf_count = 0u;
    for (int32_t k = doc.tokens[vocab].first_child; k >= 0;) {
        const int32_t v = doc.tokens[k].next_sibling;
        uint32_t id = 0u;
        if (!token_is(&doc, k, K3_JSON_STRING) || !k3_json_u32(&doc, v, &id) ||
            id >= tok->vocab_size) {
            fail(error, error_size, "invalid vocab entry");
            goto done;
        }
        char *piece = NULL;
        if (!k3_json_string_dup(&doc, k, &piece, error, error_size)) {
            goto done;
        }
        const size_t plen = strlen(piece);
        uint32_t raw_off = 0u;
        if (!arena_append(&tok->raw_arena, &tok->raw_arena_used,
                          &tok->raw_arena_cap, (const uint8_t *)piece, plen,
                          &raw_off)) {
            free(piece);
            fail(error, error_size, "out of memory appending raw piece");
            goto done;
        }
        if (tok->pieces[id].present ||
            !vocab_insert(tok, raw_off, (uint32_t)plen, id)) {
            free(piece);
            fail(error, error_size, "duplicate vocab entry for id %u", id);
            goto done;
        }

        uint8_t byte_val = 0u;
        const bool is_bf = tok->has_byte_fallback &&
                           parse_byte_fallback_name(piece, plen, &byte_val);
        uint32_t dec_off = 0u;
        size_t dec_len = 0u;
        if (is_bf) {
            if (!arena_append(&tok->dec_arena, &tok->dec_arena_used,
                              &tok->dec_arena_cap, &byte_val, 1u, &dec_off)) {
                free(piece);
                fail(error, error_size, "out of memory appending byte piece");
                goto done;
            }
            dec_len = 1u;
            tok->byte_token_ids[byte_val] = id;
            bf_count++;
        } else {
            uint8_t *dec_bytes = NULL;
            if (!decode_piece_bytes((const uint8_t *)piece, plen,
                                    &dec_bytes, &dec_len) ||
                !arena_append(&tok->dec_arena, &tok->dec_arena_used,
                              &tok->dec_arena_cap, dec_bytes, dec_len, &dec_off)) {
                free(dec_bytes);
                free(piece);
                fail(error, error_size, "out of memory appending decoded piece");
                goto done;
            }
            free(dec_bytes);
        }
        free(piece);

        tok->pieces[id].raw_offset = raw_off;
        tok->pieces[id].raw_len = (uint32_t)plen;
        tok->pieces[id].dec_offset = dec_off;
        tok->pieces[id].dec_len = (uint32_t)dec_len;
        tok->pieces[id].is_byte_fallback = is_bf ? 1u : 0u;
        tok->pieces[id].byte_value = byte_val;
        tok->pieces[id].present = 1u;

        k = doc.tokens[v].next_sibling;
    }

    for (uint32_t i = 0u; i < tok->vocab_size; i++) {
        if (!tok->pieces[i].present) {
            fail(error, error_size, "missing vocab id %u", i);
            goto done;
        }
    }
    if (tok->has_byte_fallback && strict_ergo && bf_count != 256u) {
        fail(error, error_size, "expected 256 byte fallback tokens, got %zu",
             bf_count);
        goto done;
    }

    /* Resolve unk_token. */
    const int32_t unk_tok = k3_json_object_get(&doc, model, "unk_token");
    if (token_is(&doc, unk_tok, K3_JSON_STRING)) {
        char *unk_str = NULL;
        if (!k3_json_string_dup(&doc, unk_tok, &unk_str, error, error_size)) {
            goto done;
        }
        if (!vocab_lookup(tok, (const uint8_t *)unk_str, strlen(unk_str),
                          &tok->unk_id)) {
            free(unk_str);
            fail(error, error_size, "unk_token not in vocab");
            goto done;
        }
        free(unk_str);
    } else {
        tok->unk_id = ERGO_TOKEN_UNK;
    }

    /* Populate added_tokens: mark special tokens and build trie for non-special
     * normalized=true tokens. */
    if (token_is(&doc, added, K3_JSON_ARRAY)) {
        for (int32_t item = doc.tokens[added].first_child; item >= 0;
             item = doc.tokens[item].next_sibling) {
            if (!token_is(&doc, item, K3_JSON_OBJECT)) {
                fail(error, error_size, "added_token entry is not an object");
                goto done;
            }
            uint32_t id = 0u;
            bool is_special = false;
            bool is_norm = false;
            if (!k3_json_u32(&doc, k3_json_object_get(&doc, item, "id"), &id) ||
                id >= tok->vocab_size ||
                !k3_json_bool(&doc, k3_json_object_get(&doc, item, "special"),
                              &is_special) ||
                !k3_json_bool(&doc, k3_json_object_get(&doc, item, "normalized"),
                              &is_norm)) {
                fail(error, error_size, "malformed added_token entry");
                goto done;
            }
            char *content = NULL;
            if (!k3_json_string_dup(&doc, k3_json_object_get(&doc, item, "content"),
                                    &content, error, error_size)) {
                goto done;
            }
            const size_t clen = strlen(content);
            if (is_special) {
                tok->pieces[id].is_special = 1u;
                /* For special tokens, piece() returns raw spelling unchanged. */
                tok->pieces[id].dec_offset = tok->pieces[id].raw_offset;
                tok->pieces[id].dec_len = tok->pieces[id].raw_len;
            } else if (is_norm && clen > 0u) {
                if (!trie_insert(tok, (const uint8_t *)content, clen, id)) {
                    free(content);
                    fail(error, error_size, "out of memory building added trie");
                    goto done;
                }
            }
            free(content);
        }
    }

    if (strict_ergo) {
        const struct { uint32_t id; const char *name; bool special; } req[] = {
            {ERGO_TOKEN_PAD,     "<pad>",     true},
            {ERGO_TOKEN_EOS,     "<eos>",     true},
            {ERGO_TOKEN_BOS,     "<bos>",     true},
            {ERGO_TOKEN_UNK,     "<unk>",     true},
            {ERGO_TOKEN_CTRL0,   "<ctrl0>",   true},
            {ERGO_TOKEN_CTRL1,   "<ctrl1>",   true},
            {ERGO_TOKEN_CTRL2,   "<ctrl2>",   true},
            {ERGO_TOKEN_CTRL3,   "<ctrl3>",   true},
            {ERGO_TOKEN_CTRL4,   "<ctrl4>",   true},
            {ERGO_TOKEN_CTRL100, "<ctrl100>", true},
        };
        for (size_t i = 0u; i < sizeof req / sizeof *req; i++) {
            const piece_info *p = &tok->pieces[req[i].id];
            if (p->is_special != (req[i].special ? 1u : 0u) ||
                p->raw_len != strlen(req[i].name) ||
                memcmp(tok->raw_arena + p->raw_offset, req[i].name, p->raw_len) != 0) {
                fail(error, error_size, "required token %u (%s) mismatch",
                     req[i].id, req[i].name);
                goto done;
            }
        }
    }

    /* Populate merge table. */
    const size_t mcount = doc.tokens[merges].size;
    if (mcount > 0u) {
        const size_t mslots = next_pow2(mcount * 2u);
        tok->merge_table = calloc(mslots, sizeof *tok->merge_table);
        tok->merge_mask = mslots - 1u;
        if (tok->merge_table == NULL) {
            fail(error, error_size, "out of memory allocating merge table");
            goto done;
        }
        uint32_t rank = 0u;
        uint8_t concat_buf[512];
        for (int32_t m = doc.tokens[merges].first_child; m >= 0;
             m = doc.tokens[m].next_sibling, rank++) {
            char *left_s = NULL;
            char *right_s = NULL;
            if (token_is(&doc, m, K3_JSON_ARRAY) && doc.tokens[m].size == 2u) {
                const int32_t a = doc.tokens[m].first_child;
                const int32_t b = doc.tokens[a].next_sibling;
                if (!token_is(&doc, a, K3_JSON_STRING) ||
                    !token_is(&doc, b, K3_JSON_STRING) ||
                    !k3_json_string_dup(&doc, a, &left_s, error, error_size) ||
                    !k3_json_string_dup(&doc, b, &right_s, error, error_size)) {
                    free(left_s);
                    free(right_s);
                    fail(error, error_size, "malformed merge pair at rank %u", rank);
                    goto done;
                }
            } else if (token_is(&doc, m, K3_JSON_STRING)) {
                char *joined = NULL;
                if (!k3_json_string_dup(&doc, m, &joined, error, error_size)) {
                    goto done;
                }
                const char *sp = strchr(joined, ' ');
                if (sp == NULL) {
                    free(joined);
                    fail(error, error_size, "malformed string merge at rank %u", rank);
                    goto done;
                }
                left_s = strndup(joined, (size_t)(sp - joined));
                right_s = strdup(sp + 1);
                free(joined);
                if (left_s == NULL || right_s == NULL) {
                    free(left_s);
                    free(right_s);
                    fail(error, error_size, "out of memory parsing merge");
                    goto done;
                }
            } else {
                fail(error, error_size, "unsupported merge entry at rank %u", rank);
                goto done;
            }
            const size_t llen = strlen(left_s);
            const size_t rlen = strlen(right_s);
            uint32_t lid = 0u, rid = 0u, mid = 0u;
            if (llen + rlen > sizeof concat_buf ||
                !vocab_lookup(tok, (const uint8_t *)left_s, llen, &lid) ||
                !vocab_lookup(tok, (const uint8_t *)right_s, rlen, &rid)) {
                free(left_s);
                free(right_s);
                fail(error, error_size, "merge piece missing from vocab at rank %u", rank);
                goto done;
            }
            memcpy(concat_buf, left_s, llen);
            memcpy(concat_buf + llen, right_s, rlen);
            free(left_s);
            free(right_s);
            if (!vocab_lookup(tok, concat_buf, llen + rlen, &mid)) {
                fail(error, error_size, "merged token missing from vocab at rank %u", rank);
                goto done;
            }
            if (!merge_insert(tok, lid, rid, rank, mid)) {
                fail(error, error_size, "duplicate merge at rank %u", rank);
                goto done;
            }
        }
    }

    *out = tok;
    ok = true;
done:
    k3_json_document_free(&doc);
    if (!ok) {
        ergo_tokenizer_destroy(tok);
    }
    return ok;
}

bool ergo_tokenizer_create_file(ergo_tokenizer **out, const char *path,
                                char *error, size_t error_size)
{
    if (out != NULL) {
        *out = NULL;
    }
    if (out == NULL || path == NULL) {
        return fail(error, error_size, "invalid tokenizer file arguments");
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return fail(error, error_size, "cannot open %s", path);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return fail(error, error_size, "cannot seek %s", path);
    }
    const long len = ftell(f);
    if (len <= 0) {
        fclose(f);
        return fail(error, error_size, "cannot size %s", path);
    }
    rewind(f);
    char *buf = malloc((size_t)len + 1u);
    if (buf == NULL) {
        fclose(f);
        return fail(error, error_size, "out of memory reading %s", path);
    }
    if (fread(buf, 1u, (size_t)len, f) != (size_t)len) {
        free(buf);
        fclose(f);
        return fail(error, error_size, "short read of %s", path);
    }
    fclose(f);
    buf[len] = '\0';
    const bool ok = ergo_tokenizer_create_json(out, buf, (size_t)len, true,
                                               error, error_size);
    free(buf);
    return ok;
}

bool ergo_tokenizer_create(ergo_tokenizer **out, const char *root,
                           char *error, size_t error_size)
{
    if (root == NULL) {
        return fail(error, error_size, "invalid tokenizer root");
    }
    char path[4096];
    if ((size_t)snprintf(path, sizeof path, "%s/tokenizer.json", root) >=
        sizeof path) {
        return fail(error, error_size, "tokenizer path is too long");
    }
    return ergo_tokenizer_create_file(out, path, error, error_size);
}

/* ---- BPE encoding with O(N log N) min-heap + doubly-linked list ---- */

typedef struct {
    uint32_t id;
    int32_t  prev;
    int32_t  next;
    uint32_t gen;
    uint8_t  alive;
} bpe_node;

typedef struct {
    uint32_t rank;
    int32_t  left_pos;
    int32_t  right_pos;
    uint32_t left_gen;
    uint32_t right_gen;
    uint32_t merged_id;
} bpe_heap_item;

static bool heap_less(const bpe_heap_item *a, const bpe_heap_item *b)
{
    if (a->rank != b->rank) {
        return a->rank < b->rank;
    }
    return a->left_pos < b->left_pos;
}

typedef struct {
    bpe_heap_item *data;
    size_t         count;
    size_t         cap;
} bpe_heap;

static bool heap_push(bpe_heap *h, bpe_heap_item item)
{
    if (h->count == h->cap) {
        const size_t next = h->cap ? h->cap * 2u : 128u;
        bpe_heap_item *grown = realloc(h->data, next * sizeof *grown);
        if (grown == NULL) {
            return false;
        }
        h->data = grown;
        h->cap = next;
    }
    size_t i = h->count++;
    h->data[i] = item;
    while (i > 0u) {
        const size_t p = (i - 1u) / 2u;
        if (!heap_less(&h->data[i], &h->data[p])) {
            break;
        }
        const bpe_heap_item tmp = h->data[i];
        h->data[i] = h->data[p];
        h->data[p] = tmp;
        i = p;
    }
    return true;
}

static bpe_heap_item heap_pop(bpe_heap *h)
{
    const bpe_heap_item top = h->data[0];
    h->count--;
    if (h->count > 0u) {
        h->data[0] = h->data[h->count];
        size_t i = 0u;
        for (;;) {
            const size_t l = i * 2u + 1u;
            const size_t r = l + 1u;
            size_t best = i;
            if (l < h->count && heap_less(&h->data[l], &h->data[best])) {
                best = l;
            }
            if (r < h->count && heap_less(&h->data[r], &h->data[best])) {
                best = r;
            }
            if (best == i) {
                break;
            }
            const bpe_heap_item tmp = h->data[i];
            h->data[i] = h->data[best];
            h->data[best] = tmp;
            i = best;
        }
    }
    return top;
}

/* Return byte length of a valid UTF-8 codepoint starting at p, or 0 if invalid. */
static size_t utf8_char_len(const uint8_t *p, size_t rem)
{
    if (rem == 0u) {
        return 0u;
    }
    const uint8_t c0 = p[0];
    if (c0 < 0x80u) {
        return 1u;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        if (rem < 2u || (p[1] & 0xC0u) != 0x80u || c0 < 0xC2u) {
            return 0u;
        }
        return 2u;
    }
    if ((c0 & 0xF0u) == 0xE0u) {
        if (rem < 3u || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) {
            return 0u;
        }
        if (c0 == 0xE0u && p[1] < 0xA0u) {
            return 0u;
        }
        if (c0 == 0xEDu && p[1] >= 0xA0u) {
            return 0u; /* surrogate */
        }
        return 3u;
    }
    if ((c0 & 0xF8u) == 0xF0u) {
        if (rem < 4u || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u ||
            (p[3] & 0xC0u) != 0x80u) {
            return 0u;
        }
        if (c0 == 0xF0u && p[1] < 0x90u) {
            return 0u;
        }
        if (c0 > 0xF4u || (c0 == 0xF4u && p[1] >= 0x90u)) {
            return 0u;
        }
        return 4u;
    }
    return 0u;
}

static bool encode_bpe_gap(const ergo_tokenizer *tok,
                           const uint8_t        *gap,
                           size_t                gap_len,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size)
{
    if (gap_len == 0u) {
        return true;
    }

    size_t cap = gap_len + 1u;
    bpe_node *nodes = malloc(cap * sizeof *nodes);
    if (nodes == NULL) {
        return fail(error, error_size, "out of memory allocating BPE nodes");
    }
    size_t count = 0u;

    /* Initial segmentation: UTF-8 codepoint -> vocab ID, else <0xXX> byte fallback. */
    for (size_t i = 0u; i < gap_len;) {
        size_t clen = utf8_char_len(gap + i, gap_len - i);
        uint32_t id = 0u;
        if (clen > 0u && vocab_lookup(tok, gap + i, clen, &id)) {
            nodes[count].id = id;
            nodes[count].alive = 1u;
            nodes[count].gen = 0u;
            count++;
            i += clen;
        } else {
            const size_t fb_len = clen > 0u ? clen : 1u;
            for (size_t k = 0u; k < fb_len; k++) {
                if (tok->has_byte_fallback) {
                    nodes[count].id = tok->byte_token_ids[gap[i + k]];
                    nodes[count].alive = 1u;
                    nodes[count].gen = 0u;
                    count++;
                } else {
                    /* fuse_unk */
                    if (count == 0u || nodes[count - 1u].id != tok->unk_id) {
                        nodes[count].id = tok->unk_id;
                        nodes[count].alive = 1u;
                        nodes[count].gen = 0u;
                        count++;
                    }
                }
            }
            i += fb_len;
        }
    }

    if (count == 0u) {
        free(nodes);
        return true;
    }
    if (count == 1u) {
        const bool pushed = ergo_token_buffer_push(out, nodes[0].id);
        free(nodes);
        return pushed ? true : fail(error, error_size, "out of memory pushing token");
    }

    for (size_t i = 0u; i < count; i++) {
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1u < count) ? (int32_t)(i + 1u) : -1;
    }

    bpe_heap heap = {0};
    for (size_t i = 0u; i + 1u < count; i++) {
        uint32_t rank = 0u, merged = 0u;
        if (merge_lookup(tok, nodes[i].id, nodes[i + 1u].id, &rank, &merged)) {
            const bpe_heap_item it = {
                rank, (int32_t)i, (int32_t)(i + 1u), 0u, 0u, merged
            };
            if (!heap_push(&heap, it)) {
                free(heap.data);
                free(nodes);
                return fail(error, error_size, "out of memory growing BPE heap");
            }
        }
    }

    while (heap.count > 0u) {
        const bpe_heap_item it = heap_pop(&heap);
        bpe_node *L = &nodes[it.left_pos];
        bpe_node *R = &nodes[it.right_pos];
        if (!L->alive || !R->alive || L->next != it.right_pos ||
            L->gen != it.left_gen || R->gen != it.right_gen) {
            continue;
        }

        /* Merge R into L. */
        L->id = it.merged_id;
        L->gen++;
        R->alive = 0u;
        L->next = R->next;
        if (R->next >= 0) {
            nodes[R->next].prev = it.left_pos;
        }

        if (L->prev >= 0) {
            const int32_t p = L->prev;
            uint32_t rank = 0u, merged = 0u;
            if (merge_lookup(tok, nodes[p].id, L->id, &rank, &merged)) {
                const bpe_heap_item nit = {
                    rank, p, it.left_pos, nodes[p].gen, L->gen, merged
                };
                if (!heap_push(&heap, nit)) {
                    free(heap.data);
                    free(nodes);
                    return fail(error, error_size, "out of memory growing BPE heap");
                }
            }
        }
        if (L->next >= 0) {
            const int32_t n = L->next;
            uint32_t rank = 0u, merged = 0u;
            if (merge_lookup(tok, L->id, nodes[n].id, &rank, &merged)) {
                const bpe_heap_item nit = {
                    rank, it.left_pos, n, L->gen, nodes[n].gen, merged
                };
                if (!heap_push(&heap, nit)) {
                    free(heap.data);
                    free(nodes);
                    return fail(error, error_size, "out of memory growing BPE heap");
                }
            }
        }
    }

    bool ok = true;
    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (!ergo_token_buffer_push(out, nodes[cur].id)) {
            ok = fail(error, error_size, "out of memory appending tokens");
            break;
        }
    }
    free(heap.data);
    free(nodes);
    return ok;
}

bool ergo_tokenizer_encode(const ergo_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size)
{
    if (tok == NULL || out == NULL || (text == NULL && text_size > 0u)) {
        return fail(error, error_size, "invalid encode arguments");
    }
    if (text_size == 0u) {
        return true;
    }

    /* Step 1: Normalizer Replace(" " -> "▁"). */
    size_t norm_cap = text_size;
    for (size_t i = 0u; i < text_size; i++) {
        if (text[i] == ' ') {
            norm_cap += 2u;
        }
    }
    uint8_t *norm = malloc(norm_cap + 1u);
    if (norm == NULL) {
        return fail(error, error_size, "out of memory normalizing text");
    }
    size_t norm_len = 0u;
    for (size_t i = 0u; i < text_size; i++) {
        if (text[i] == ' ') {
            norm[norm_len++] = kSpaceMark[0];
            norm[norm_len++] = kSpaceMark[1];
            norm[norm_len++] = kSpaceMark[2];
        } else {
            norm[norm_len++] = (uint8_t)text[i];
        }
    }
    norm[norm_len] = 0u;

    /* Step 2: Leftmost-longest split on normalized=true non-special added tokens,
     * running BPE over each unmatched gap. */
    bool ok = true;
    size_t gap_start = 0u;
    for (size_t pos = 0u; pos < norm_len;) {
        int32_t match_id = -1;
        size_t match_len = 0u;
        if (tok->trie_count > 0u) {
            int32_t node = 0;
            for (size_t j = pos; j < norm_len; j++) {
                node = tok->added_trie[node].child[norm[j]];
                if (node < 0) {
                    break;
                }
                if (tok->added_trie[node].token_id >= 0) {
                    match_id = tok->added_trie[node].token_id;
                    match_len = j - pos + 1u;
                }
            }
        }
        if (match_id >= 0) {
            if (pos > gap_start) {
                if (!encode_bpe_gap(tok, norm + gap_start, pos - gap_start,
                                    out, error, error_size)) {
                    ok = false;
                    break;
                }
            }
            if (!ergo_token_buffer_push(out, (uint32_t)match_id)) {
                ok = fail(error, error_size, "out of memory pushing added token");
                break;
            }
            pos += match_len;
            gap_start = pos;
        } else {
            pos++;
        }
    }
    if (ok && norm_len > gap_start) {
        ok = encode_bpe_gap(tok, norm + gap_start, norm_len - gap_start,
                            out, error, error_size);
    }

    free(norm);
    return ok;
}

bool ergo_tokenizer_piece(const ergo_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special)
{
    if (tok == NULL || id >= tok->vocab_size || !tok->pieces[id].present) {
        return false;
    }
    const piece_info *p = &tok->pieces[id];
    if (is_special != NULL) {
        *is_special = p->is_special != 0u;
    }
    if (bytes != NULL) {
        *bytes = p->is_special ? (tok->raw_arena + p->raw_offset)
                               : (tok->dec_arena + p->dec_offset);
    }
    if (size != NULL) {
        *size = p->is_special ? p->raw_len : p->dec_len;
    }
    return true;
}

bool ergo_tokenizer_decode(const ergo_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size)
{
    if (tok == NULL || text == NULL || (ids == NULL && count > 0u)) {
        return false;
    }
    size_t total = 0u;
    for (size_t i = 0u; i < count; i++) {
        const uint8_t *b = NULL;
        size_t blen = 0u;
        bool sp = false;
        if (!ergo_tokenizer_piece(tok, ids[i], &b, &blen, &sp)) {
            return false;
        }
        if (skip_special && sp) {
            continue;
        }
        total += blen;
    }
    char *buf = malloc(total + 1u);
    if (buf == NULL) {
        return false;
    }
    size_t pos = 0u;
    for (size_t i = 0u; i < count; i++) {
        const uint8_t *b = NULL;
        size_t blen = 0u;
        bool sp = false;
        ergo_tokenizer_piece(tok, ids[i], &b, &blen, &sp);
        if (skip_special && sp) {
            continue;
        }
        if (blen > 0u) {
            memcpy(buf + pos, b, blen);
            pos += blen;
        }
    }
    buf[pos] = '\0';
    *text = buf;
    if (text_size != NULL) {
        *text_size = pos;
    }
    return true;
}

/* ---- Chat template rendering (exact chat_template.jinja contract) ---- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} strbuf;

static bool sb_append(strbuf *sb, const char *s, size_t n)
{
    if (n == 0u) {
        return true;
    }
    if (sb->len + n + 1u > sb->cap) {
        size_t next = sb->cap ? sb->cap * 2u : 256u;
        while (next < sb->len + n + 1u) {
            next *= 2u;
        }
        char *grown = realloc(sb->data, next);
        if (grown == NULL) {
            return false;
        }
        sb->data = grown;
        sb->cap = next;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool sb_puts(strbuf *sb, const char *s)
{
    return sb_append(sb, s, strlen(s));
}

/* Compact UTF-8 JSON serializer preserving exact client key order (matching
 * Python json.dumps(..., ensure_ascii=False, separators=(',', ':'), sort_keys=False)). */
static bool sb_append_json_raw_string(strbuf *sb, const k3_json_document *doc,
                                      int32_t tok, char *error, size_t error_size)
{
    char *decoded = NULL;
    if (!k3_json_string_dup(doc, tok, &decoded, error, error_size)) {
        return false;
    }
    char *escaped = NULL;
    size_t escaped_len = 0u;
    const bool ok = k3_json_escape(decoded, strlen(decoded), &escaped,
                                   &escaped_len, error, error_size) &&
                    sb_append(sb, escaped, escaped_len);
    free(decoded);
    free(escaped);
    return ok;
}

static bool sb_append_json_value(strbuf *sb, const k3_json_document *doc,
                                 int32_t tok, char *error, size_t error_size)
{
    const k3_json_token *t = &doc->tokens[tok];
    switch (t->type) {
    case K3_JSON_STRING:
        return sb_append_json_raw_string(sb, doc, tok, error, error_size);
    case K3_JSON_NUMBER:
    case K3_JSON_TRUE:
    case K3_JSON_FALSE:
    case K3_JSON_NULL:
        return sb_append(sb, doc->source + t->start, t->end - t->start);
    case K3_JSON_ARRAY: {
        if (!sb_puts(sb, "[")) {
            return false;
        }
        bool first = true;
        for (int32_t c = t->first_child; c >= 0; c = doc->tokens[c].next_sibling) {
            if (!first && !sb_puts(sb, ",")) {
                return false;
            }
            first = false;
            if (!sb_append_json_value(sb, doc, c, error, error_size)) {
                return false;
            }
        }
        return sb_puts(sb, "]");
    }
    case K3_JSON_OBJECT: {
        if (!sb_puts(sb, "{")) {
            return false;
        }
        bool first = true;
        for (int32_t k = t->first_child; k >= 0;) {
            const int32_t v = doc->tokens[k].next_sibling;
            if (!first && !sb_puts(sb, ",")) {
                return false;
            }
            first = false;
            if (!sb_append_json_raw_string(sb, doc, k, error, error_size) ||
                !sb_puts(sb, ":") ||
                !sb_append_json_value(sb, doc, v, error, error_size)) {
                return false;
            }
            k = doc->tokens[v].next_sibling;
        }
        return sb_puts(sb, "}");
    }
    default:
        return fail(error, error_size, "invalid JSON token type");
    }
}

/* Format OpenAI tools array identically to chat_template.jinja tool_definitions(). */
static bool format_tool_definitions(const char *tools_json, strbuf *sb,
                                    char *error, size_t error_size)
{
    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, tools_json, strlen(tools_json), error, error_size)) {
        return false;
    }
    bool ok = false;
    if (!token_is(&doc, doc.root, K3_JSON_ARRAY)) {
        fail(error, error_size, "tools_json must be a JSON array");
        goto done;
    }
    if (doc.tokens[doc.root].size == 0u) {
        ok = true;
        goto done;
    }
    if (!sb_puts(sb, "\nThe tool definition is:\n\n```json\n[")) {
        fail(error, error_size, "out of memory formatting tools");
        goto done;
    }
    bool first_tool = true;
    for (int32_t item = doc.tokens[doc.root].first_child; item >= 0;
         item = doc.tokens[item].next_sibling) {
        if (!token_is(&doc, item, K3_JSON_OBJECT)) {
            fail(error, error_size, "tool entry must be a JSON object");
            goto done;
        }
        const int32_t fn = k3_json_object_get(&doc, item, "function");
        if (!token_is(&doc, fn, K3_JSON_OBJECT)) {
            fail(error, error_size, "tool entry missing function object");
            goto done;
        }
        const int32_t name = k3_json_object_get(&doc, fn, "name");
        if (!token_is(&doc, name, K3_JSON_STRING)) {
            fail(error, error_size, "tool function missing name");
            goto done;
        }
        const int32_t desc = k3_json_object_get(&doc, fn, "description");
        const int32_t params = k3_json_object_get(&doc, fn, "parameters");

        if (!first_tool && !sb_puts(sb, ",")) {
            goto done;
        }
        first_tool = false;
        if (!sb_puts(sb, "{\"type\":\"function\",\"function\":{\"name\":") ||
            !sb_append_json_raw_string(sb, &doc, name, error, error_size) ||
            !sb_puts(sb, ",\"description\":")) {
            goto done;
        }
        if (token_is(&doc, desc, K3_JSON_STRING)) {
            if (!sb_append_json_raw_string(sb, &doc, desc, error, error_size)) {
                goto done;
            }
        } else {
            if (!sb_puts(sb, "\"\"")) {
                goto done;
            }
        }
        if (!sb_puts(sb, ",\"parameters\":{")) {
            goto done;
        }

        /* Preserve client key order, injecting root "type":"object" and
         * "properties":{} when missing, matching chat_template.jinja. */
        if (params < 0 || token_is(&doc, params, K3_JSON_NULL)) {
            if (!sb_puts(sb, "\"type\":\"object\",\"properties\":{}")) {
                goto done;
            }
        } else if (!token_is(&doc, params, K3_JSON_OBJECT)) {
            fail(error, error_size, "tool parameters must be a JSON object");
            goto done;
        } else {
            const bool has_type = k3_json_object_get(&doc, params, "type") >= 0;
            const bool has_props = k3_json_object_get(&doc, params, "properties") >= 0;
            bool first_k = true;
            if (!has_type) {
                if (!sb_puts(sb, "\"type\":\"object\"")) {
                    goto done;
                }
                first_k = false;
                if (!has_props && !sb_puts(sb, ",\"properties\":{}")) {
                    goto done;
                }
            }
            for (int32_t k = doc.tokens[params].first_child; k >= 0;) {
                const int32_t v = doc.tokens[k].next_sibling;
                if (!first_k && !sb_puts(sb, ",")) {
                    goto done;
                }
                first_k = false;
                if (!sb_append_json_raw_string(sb, &doc, k, error, error_size) ||
                    !sb_puts(sb, ":") ||
                    !sb_append_json_value(sb, &doc, v, error, error_size)) {
                    goto done;
                }
                if (k3_json_string_equal(&doc, k, "type") && !has_props) {
                    if (!sb_puts(sb, ",\"properties\":{}")) {
                        goto done;
                    }
                }
                k = doc.tokens[v].next_sibling;
            }
        }
        if (!sb_puts(sb, "}}}")) {
            goto done;
        }
    }
    if (!sb_puts(sb, "]\n```")) {
        goto done;
    }
    ok = true;
done:
    k3_json_document_free(&doc);
    return ok;
}

static const char *role_label(ergo_chat_role role)
{
    switch (role) {
    case ERGO_ROLE_SYSTEM:
    case ERGO_ROLE_DEVELOPER: return "System";
    case ERGO_ROLE_USER:      return "User";
    case ERGO_ROLE_ASSISTANT: return "Assistant";
    case ERGO_ROLE_TOOL:
    case ERGO_ROLE_FUNCTION:  return "CodeExecutor";
    default:                  return NULL;
    }
}

static bool encode_text(const ergo_tokenizer *tok, const char *s,
                        ergo_token_buffer *out, char *error, size_t error_size)
{
    if (s == NULL || s[0] == '\0') {
        return true;
    }
    return ergo_tokenizer_encode(tok, s, strlen(s), out, error, error_size);
}

static bool render_turn(const ergo_tokenizer   *tok,
                        const ergo_chat_message *msg,
                        bool                    *started,
                        const char             **pending_tools_text,
                        ergo_token_buffer       *out,
                        char                    *error,
                        size_t                   error_size)
{
    const char *label = role_label(msg->role);
    if (label == NULL) {
        return fail(error, error_size, "unsupported chat role %d", (int)msg->role);
    }
    char prefix[32];
    snprintf(prefix, sizeof prefix, "%s%s", *started ? "\n" : "", label);
    *started = true;

    if (!encode_text(tok, prefix, out, error, error_size) ||
        !ergo_token_buffer_push(out, ERGO_TOKEN_CTRL0)) {
        return false;
    }

    if (msg->role == ERGO_ROLE_ASSISTANT) {
        if (!ergo_token_buffer_push(out, ERGO_TOKEN_CTRL1) ||
            !encode_text(tok, msg->reasoning, out, error, error_size) ||
            !ergo_token_buffer_push(out, ERGO_TOKEN_CTRL2) ||
            !encode_text(tok, msg->content, out, error, error_size)) {
            return false;
        }
        for (size_t c = 0u; c < msg->tool_call_count; c++) {
            const ergo_chat_tool_call *tc = &msg->tool_calls[c];
            if (tc->name == NULL || tc->name[0] == '\0') {
                return fail(error, error_size, "tool call missing name");
            }
            char *name_json = NULL;
            size_t name_len = 0u;
            if (!k3_json_escape(tc->name, strlen(tc->name), &name_json,
                                &name_len, error, error_size)) {
                return false;
            }
            const char *args = (tc->arguments != NULL && tc->arguments[0] != '\0')
                                   ? tc->arguments
                                   : "{}";
            strbuf sb = {0};
            const bool built = sb_puts(&sb, "{\"name\":") &&
                               sb_append(&sb, name_json, name_len) &&
                               sb_puts(&sb, ",\"arguments\":") &&
                               sb_puts(&sb, args) &&
                               sb_puts(&sb, "}");
            free(name_json);
            if (!built) {
                free(sb.data);
                return fail(error, error_size, "out of memory formatting tool call");
            }
            const bool ok = ergo_token_buffer_push(out, ERGO_TOKEN_CTRL3) &&
                            ergo_tokenizer_encode(tok, sb.data, sb.len, out,
                                                  error, error_size) &&
                            ergo_token_buffer_push(out, ERGO_TOKEN_CTRL4);
            free(sb.data);
            if (!ok) {
                return false;
            }
        }
    } else {
        if (!encode_text(tok, msg->content, out, error, error_size)) {
            return false;
        }
        if ((msg->role == ERGO_ROLE_SYSTEM || msg->role == ERGO_ROLE_DEVELOPER) &&
            *pending_tools_text != NULL) {
            if (!encode_text(tok, *pending_tools_text, out, error, error_size)) {
                return false;
            }
            *pending_tools_text = NULL;
        }
    }

    return ergo_token_buffer_push(out, ERGO_TOKEN_CTRL100);
}

bool ergo_chat_render(const ergo_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const ergo_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size)
{
    if (tok == NULL || out == NULL || (messages == NULL && message_count > 0u)) {
        return fail(error, error_size, "invalid chat render arguments");
    }

    const bool add_gen = options != NULL ? options->add_generation_prompt : true;
    const bool think = options != NULL ? options->enable_thinking : true;
    strbuf tools_sb = {0};
    const char *pending_tools = NULL;
    if (options != NULL && options->tools_json != NULL &&
        options->tools_json[0] != '\0') {
        if (!format_tool_definitions(options->tools_json, &tools_sb,
                                     error, error_size)) {
            free(tools_sb.data);
            return false;
        }
        if (tools_sb.len > 0u) {
            pending_tools = tools_sb.data;
        }
    }

    bool has_system = false;
    for (size_t i = 0u; i < message_count; i++) {
        if (messages[i].role == ERGO_ROLE_SYSTEM ||
            messages[i].role == ERGO_ROLE_DEVELOPER) {
            has_system = true;
            break;
        }
    }

    bool ok = true;
    bool started = false;
    if (!has_system) {
        ergo_chat_message sys;
        memset(&sys, 0, sizeof sys);
        sys.role = ERGO_ROLE_SYSTEM;
        sys.content = ERGO_DEFAULT_SYSTEM_PROMPT;
        ok = render_turn(tok, &sys, &started, &pending_tools, out,
                         error, error_size);
    }

    bool answered = false;
    for (size_t i = 0u; ok && i < message_count; i++) {
        const ergo_chat_message *m = &messages[i];
        if ((m->role == ERGO_ROLE_TOOL || m->role == ERGO_ROLE_FUNCTION) &&
            answered) {
            continue;
        }
        answered = false;
        ok = render_turn(tok, m, &started, &pending_tools, out,
                         error, error_size);
        if (ok && m->role == ERGO_ROLE_ASSISTANT && m->tool_call_count > 0u) {
            answered = true;
            /* Collect contiguous following tool/function messages. */
            size_t r_end = i + 1u;
            while (r_end < message_count &&
                   (messages[r_end].role == ERGO_ROLE_TOOL ||
                    messages[r_end].role == ERGO_ROLE_FUNCTION)) {
                r_end++;
            }
            const size_t r_count = r_end - (i + 1u);
            if (r_count > 0u) {
                bool *emitted = calloc(r_count, sizeof *emitted);
                if (emitted == NULL) {
                    ok = fail(error, error_size, "out of memory reordering tools");
                    break;
                }
                /* Emit results matching unique defined call_ids in call order. */
                for (size_t c = 0u; ok && c < m->tool_call_count; c++) {
                    const char *cid = m->tool_calls[c].id;
                    if (cid == NULL || cid[0] == '\0') {
                        continue;
                    }
                    bool dup = false;
                    for (size_t prev = 0u; prev < c; prev++) {
                        if (m->tool_calls[prev].id != NULL &&
                            strcmp(m->tool_calls[prev].id, cid) == 0) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) {
                        continue;
                    }
                    for (size_t r = 0u; ok && r < r_count; r++) {
                        const ergo_chat_message *rm = &messages[i + 1u + r];
                        if (!emitted[r] && rm->tool_call_id != NULL &&
                            strcmp(rm->tool_call_id, cid) == 0) {
                            emitted[r] = true;
                            ok = render_turn(tok, rm, &started, &pending_tools,
                                             out, error, error_size);
                        }
                    }
                }
                /* Emit any remaining unmatched results in original order. */
                for (size_t r = 0u; ok && r < r_count; r++) {
                    if (!emitted[r]) {
                        ok = render_turn(tok, &messages[i + 1u + r], &started,
                                         &pending_tools, out, error, error_size);
                    }
                }
                free(emitted);
            }
        }
    }

    if (ok && add_gen) {
        ok = encode_text(tok, "\nAssistant", out, error, error_size) &&
             ergo_token_buffer_push(out, ERGO_TOKEN_CTRL0) &&
             ergo_token_buffer_push(out, ERGO_TOKEN_CTRL1) &&
             (think || ergo_token_buffer_push(out, ERGO_TOKEN_CTRL2));
    }

    free(tools_sb.data);
    return ok;
}

/* ---- Control-token-ID response parser ---- */

void ergo_parsed_response_free(ergo_parsed_response *resp)
{
    if (resp == NULL) {
        return;
    }
    free(resp->reasoning);
    free(resp->content);
    for (size_t i = 0u; i < resp->tool_call_count; i++) {
        free(resp->tool_call_jsons[i]);
    }
    free(resp->tool_call_jsons);
    memset(resp, 0, sizeof *resp);
}

bool ergo_response_parse(const ergo_tokenizer *tok,
                         const uint32_t       *ids,
                         size_t                count,
                         bool                  thinking_open,
                         ergo_parsed_response *out,
                         char                 *error,
                         size_t                error_size)
{
    if (tok == NULL || out == NULL || (ids == NULL && count > 0u)) {
        return fail(error, error_size, "invalid response parse arguments");
    }
    memset(out, 0, sizeof *out);

    enum { ST_THINK = 0, ST_CONTENT = 1, ST_TOOL = 2 } state =
        thinking_open ? ST_THINK : ST_CONTENT;
    strbuf think_sb = {0}, content_sb = {0}, tool_sb = {0};
    bool ok = true;

    for (size_t i = 0u; i < count && ok; i++) {
        const uint32_t id = ids[i];
        if (id == ERGO_TOKEN_CTRL100 || id == ERGO_TOKEN_EOS) {
            if (state == ST_TOOL) {
                ok = fail(error, error_size, "unclosed tool call at EOS");
                break;
            }
            out->stopped_on_eos = true;
            break;
        }
        if (state == ST_THINK) {
            if (id == ERGO_TOKEN_CTRL2) {
                state = ST_CONTENT;
                continue;
            }
            const uint8_t *b = NULL;
            size_t blen = 0u;
            bool sp = false;
            if (!ergo_tokenizer_piece(tok, id, &b, &blen, &sp)) {
                ok = fail(error, error_size, "invalid token id %u", id);
                break;
            }
            if (sp) {
                ok = fail(error, error_size,
                          "unexpected special token %u inside reasoning block", id);
                break;
            }
            if (!sb_append(&think_sb, (const char *)b, blen)) {
                ok = fail(error, error_size, "out of memory decoding reasoning");
            }
        } else if (state == ST_CONTENT) {
            if (id == ERGO_TOKEN_CTRL3) {
                tool_sb.len = 0u;
                state = ST_TOOL;
                continue;
            }
            const uint8_t *b = NULL;
            size_t blen = 0u;
            bool sp = false;
            if (!ergo_tokenizer_piece(tok, id, &b, &blen, &sp)) {
                ok = fail(error, error_size, "invalid token id %u", id);
                break;
            }
            if (sp) {
                ok = fail(error, error_size,
                          "unexpected special token %u in assistant content", id);
                break;
            }
            if (!sb_append(&content_sb, (const char *)b, blen)) {
                ok = fail(error, error_size, "out of memory decoding content");
            }
        } else { /* ST_TOOL */
            if (id == ERGO_TOKEN_CTRL4) {
                char **grown = realloc(out->tool_call_jsons,
                                       (out->tool_call_count + 1u) * sizeof *grown);
                char *copy = strdup(tool_sb.data != NULL ? tool_sb.data : "");
                if (grown == NULL || copy == NULL) {
                    free(copy);
                    ok = fail(error, error_size, "out of memory storing tool call");
                    break;
                }
                out->tool_call_jsons = grown;
                out->tool_call_jsons[out->tool_call_count++] = copy;
                state = ST_CONTENT;
                continue;
            }
            const uint8_t *b = NULL;
            size_t blen = 0u;
            bool sp = false;
            if (!ergo_tokenizer_piece(tok, id, &b, &blen, &sp)) {
                ok = fail(error, error_size, "invalid token id %u", id);
                break;
            }
            if (sp) {
                ok = fail(error, error_size,
                          "unexpected special token %u inside tool call", id);
                break;
            }
            if (!sb_append(&tool_sb, (const char *)b, blen)) {
                ok = fail(error, error_size, "out of memory decoding tool call");
            }
        }
    }

    free(tool_sb.data);
    if (!ok) {
        free(think_sb.data);
        free(content_sb.data);
        ergo_parsed_response_free(out);
        return false;
    }
    out->reasoning = think_sb.data != NULL ? think_sb.data : strdup("");
    out->reasoning_size = think_sb.len;
    out->content = content_sb.data != NULL ? content_sb.data : strdup("");
    out->content_size = content_sb.len;
    return true;
}

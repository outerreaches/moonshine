#include "ergo_openai.h"

#include "k3_json.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} strbuf;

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

static bool sb_reserve(strbuf *sb, size_t extra)
{
    if (sb->len + extra + 1u <= sb->cap) return true;
    size_t nc = sb->cap ? sb->cap * 2u : 512u;
    while (nc < sb->len + extra + 1u) nc *= 2u;
    char *p = (char *)realloc(sb->data, nc);
    if (!p) return false;
    sb->data = p;
    sb->cap = nc;
    return true;
}

static bool sb_append(strbuf *sb, const char *s, size_t n)
{
    if (!sb_reserve(sb, n)) return false;
    if (n > 0u) memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool sb_puts(strbuf *sb, const char *s)
{
    return sb_append(sb, s, strlen(s));
}

static bool sb_printf(strbuf *sb, const char *fmt, ...)
{
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return false;
    }
    if (!sb_reserve(sb, (size_t)need)) {
        va_end(ap2);
        return false;
    }
    vsnprintf(sb->data + sb->len, (size_t)need + 1u, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)need;
    return true;
}

static bool sb_append_json_str(strbuf *sb, const char *s, size_t n)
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

/* Scope tool call IDs by completion_id + index consistently across JSON and SSE responses. */
static bool sb_append_call_id(strbuf *sb, const char *completion_id, size_t index)
{
    strbuf id = { NULL, 0u, 0u };
    const char *cid = (completion_id && completion_id[0]) ? completion_id : "0";
    const bool ok = sb_printf(&id, "call_%s_%zu", cid, index) &&
                    sb_append_json_str(sb, id.data, id.len);
    free(id.data);
    return ok;
}

static bool req_track_str(ergo_openai_request *req, char *s)
{
    if (!s) return true;
    char **arr = (char **)realloc(
        req->owned_strings, (req->owned_string_count + 1u) * sizeof(char *));
    if (!arr) {
        free(s);
        return false;
    }
    req->owned_strings = arr;
    req->owned_strings[req->owned_string_count++] = s;
    return true;
}

static bool req_track_tcs(ergo_openai_request *req, ergo_chat_tool_call *tcs)
{
    if (!tcs) return true;
    ergo_chat_tool_call **arr = (ergo_chat_tool_call **)realloc(
        req->owned_tc_arrays,
        (req->owned_tc_array_count + 1u) * sizeof(ergo_chat_tool_call *));
    if (!arr) {
        free(tcs);
        return false;
    }
    req->owned_tc_arrays = arr;
    req->owned_tc_arrays[req->owned_tc_array_count++] = tcs;
    return true;
}

static bool parse_number_double(const k3_json_document *doc,
                                int32_t                 tok,
                                double                 *out)
{
    if (tok < 0 || doc->tokens[tok].type != K3_JSON_NUMBER) return false;
    const size_t st = doc->tokens[tok].start;
    const size_t en = doc->tokens[tok].end;
    if (en <= st || en - st >= 64u) return false;
    char buf[64];
    memcpy(buf, doc->source + st, en - st);
    buf[en - st] = '\0';
    char *endp = NULL;
    errno = 0;
    const double v = strtod(buf, &endp);
    if (errno != 0 || endp != buf + (en - st) || !isfinite(v)) return false;
    *out = v;
    return true;
}

static bool parse_content_field(const k3_json_document *doc,
                                int32_t                 tok,
                                char                  **out_str,
                                char                   *error,
                                size_t                  error_size)
{
    *out_str = NULL;
    if (tok < 0 || doc->tokens[tok].type == K3_JSON_NULL) {
        *out_str = strdup("");
        return *out_str != NULL;
    }
    if (doc->tokens[tok].type == K3_JSON_STRING) {
        return k3_json_string_dup(doc, tok, out_str, error, error_size);
    }
    if (doc->tokens[tok].type == K3_JSON_ARRAY) {
        /* OpenAI content parts array: [{"type":"text","text":"..."}, ...] */
        strbuf sb = { NULL, 0u, 0u };
        if (!sb_puts(&sb, "")) return false;
        const size_t n = doc->tokens[tok].size;
        for (size_t i = 0u; i < n; i++) {
            const int32_t part = k3_json_array_get(doc, tok, i);
            if (part < 0 || doc->tokens[part].type != K3_JSON_OBJECT) {
                free(sb.data);
                return fail(error, error_size, "content array item %zu must be object", i);
            }
            const int32_t type_tok = k3_json_object_get(doc, part, "type");
            if (type_tok < 0 || !k3_json_string_equal(doc, type_tok, "text")) {
                free(sb.data);
                return fail(error, error_size, "unsupported non-text content part (text-only model)");
            }
            const int32_t text_tok = k3_json_object_get(doc, part, "text");
            char *piece = NULL;
            if (text_tok < 0 || !k3_json_string_dup(doc, text_tok, &piece, error, error_size)) {
                free(sb.data);
                return fail(error, error_size, "text content part missing string 'text'");
            }
            const bool ok = sb_puts(&sb, piece);
            free(piece);
            if (!ok) {
                free(sb.data);
                return false;
            }
        }
        *out_str = sb.data;
        return true;
    }
    return fail(error, error_size, "message.content must be string, null, or text-parts array");
}

static bool parse_role(const k3_json_document *doc,
                       int32_t                 tok,
                       ergo_chat_role         *out)
{
    if (tok < 0 || doc->tokens[tok].type != K3_JSON_STRING) return false;
    if (k3_json_string_equal(doc, tok, "system"))    { *out = ERGO_ROLE_SYSTEM; return true; }
    if (k3_json_string_equal(doc, tok, "developer")) { *out = ERGO_ROLE_DEVELOPER; return true; }
    if (k3_json_string_equal(doc, tok, "user"))      { *out = ERGO_ROLE_USER; return true; }
    if (k3_json_string_equal(doc, tok, "assistant")) { *out = ERGO_ROLE_ASSISTANT; return true; }
    if (k3_json_string_equal(doc, tok, "tool"))      { *out = ERGO_ROLE_TOOL; return true; }
    if (k3_json_string_equal(doc, tok, "function"))  { *out = ERGO_ROLE_FUNCTION; return true; }
    return false;
}

void ergo_openai_request_free(ergo_openai_request *req)
{
    if (!req) return;
    free(req->model);
    free(req->messages);
    free(req->tools_json);
    free(req->tool_names);
    for (size_t i = 0u; i < req->stop_count; i++) {
        free(req->stop_seqs[i]);
    }
    for (size_t i = 0u; i < req->owned_string_count; i++) {
        free(req->owned_strings[i]);
    }
    free(req->owned_strings);
    for (size_t i = 0u; i < req->owned_tc_array_count; i++) {
        free(req->owned_tc_arrays[i]);
    }
    free(req->owned_tc_arrays);
    memset(req, 0, sizeof *req);
}

bool ergo_openai_parse_request(const char          *json,
                               size_t               json_size,
                               uint32_t             default_max_tokens,
                               uint32_t             max_tokens_cap,
                               ergo_openai_request *req,
                               char                *error,
                               size_t               error_size)
{
    if (req) memset(req, 0, sizeof *req);
    if (error && error_size) error[0] = '\0';
    if (!json || json_size == 0u || !req) {
        return fail(error, error_size, "empty request body");
    }

    req->max_tokens = default_max_tokens;
    req->stream = false;
    req->enable_thinking = true;
    req->temperature = 0.0f;
    req->top_p = 1.0f;
    req->top_k = 0u;

    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, json, json_size, error, error_size) ||
        doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        if (!error || !error[0]) fail(error, error_size, "request body must be a JSON object");
        return false;
    }

    /* Optional model string (defaults to ERGO_OPENAI_MODEL_ID). */
    const int32_t model_tok = k3_json_object_get(&doc, doc.root, "model");
    if (model_tok >= 0) {
        if (!k3_json_string_dup(&doc, model_tok, &req->model, error, error_size)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return false;
        }
    } else {
        req->model = strdup(ERGO_OPENAI_MODEL_ID);
    }

    /* Optional stream flag. */
    const int32_t stream_tok = k3_json_object_get(&doc, doc.root, "stream");
    if (stream_tok >= 0 && !k3_json_bool(&doc, stream_tok, &req->stream)) {
        k3_json_document_free(&doc);
        ergo_openai_request_free(req);
        return fail(error, error_size, "'stream' must be a boolean");
    }

    /* Optional max_completion_tokens / max_tokens. */
    const int32_t mct_tok = k3_json_object_get(&doc, doc.root, "max_completion_tokens");
    const int32_t mt_tok = k3_json_object_get(&doc, doc.root, "max_tokens");
    const int32_t chosen_mt = (mct_tok >= 0) ? mct_tok : mt_tok;
    if (chosen_mt >= 0 && doc.tokens[chosen_mt].type != K3_JSON_NULL) {
        uint32_t v = 0u;
        if (!k3_json_u32(&doc, chosen_mt, &v) || v == 0u) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'max_tokens' must be a positive integer");
        }
        req->max_tokens = (v > max_tokens_cap) ? max_tokens_cap : v;
    }

    /* Optional temperature / top_p / top_k / seed. */
    const int32_t temp_tok = k3_json_object_get(&doc, doc.root, "temperature");
    if (temp_tok >= 0 && doc.tokens[temp_tok].type != K3_JSON_NULL) {
        double tv = 0.0;
        if (!parse_number_double(&doc, temp_tok, &tv) || tv < 0.0 || tv > 10.0) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'temperature' must be in [0, 10]");
        }
        req->temperature = (float)tv;
    }
    const int32_t topp_tok = k3_json_object_get(&doc, doc.root, "top_p");
    if (topp_tok >= 0 && doc.tokens[topp_tok].type != K3_JSON_NULL) {
        double pv = 1.0;
        if (!parse_number_double(&doc, topp_tok, &pv) || pv <= 0.0 || pv > 1.0) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'top_p' must be in (0, 1]");
        }
        req->top_p = (float)pv;
    }
    const int32_t topk_tok = k3_json_object_get(&doc, doc.root, "top_k");
    if (topk_tok >= 0 && doc.tokens[topk_tok].type != K3_JSON_NULL) {
        uint32_t kv = 0u;
        if (!k3_json_u32(&doc, topk_tok, &kv)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'top_k' must be a non-negative integer");
        }
        req->top_k = kv;
    }
    const int32_t seed_tok = k3_json_object_get(&doc, doc.root, "seed");
    if (seed_tok >= 0 && doc.tokens[seed_tok].type != K3_JSON_NULL) {
        uint64_t sv = 0u;
        if (!k3_json_u64(&doc, seed_tok, &sv)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'seed' must be a non-negative integer");
        }
        req->has_seed = true;
        req->seed = sv;
    }

    /* Optional enable_thinking (top-level or inside chat_template_kwargs). */
    const int32_t eth_tok = k3_json_object_get(&doc, doc.root, "enable_thinking");
    if (eth_tok >= 0) {
        if (!k3_json_bool(&doc, eth_tok, &req->enable_thinking)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'enable_thinking' must be boolean");
        }
    }
    const int32_t ctk_tok = k3_json_object_get(&doc, doc.root, "chat_template_kwargs");
    if (ctk_tok >= 0 && doc.tokens[ctk_tok].type == K3_JSON_OBJECT) {
        const int32_t t2 = k3_json_object_get(&doc, ctk_tok, "enable_thinking");
        if (t2 >= 0 && !k3_json_bool(&doc, t2, &req->enable_thinking)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'chat_template_kwargs.enable_thinking' must be boolean");
        }
    }

    /* Optional stop (string or array of up to 4 strings). */
    const int32_t stop_tok = k3_json_object_get(&doc, doc.root, "stop");
    if (stop_tok >= 0 && doc.tokens[stop_tok].type != K3_JSON_NULL) {
        if (doc.tokens[stop_tok].type == K3_JSON_STRING) {
            if (!k3_json_string_dup(&doc, stop_tok, &req->stop_seqs[0], error, error_size)) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return false;
            }
            if (req->stop_seqs[0][0] != '\0') req->stop_count = 1u;
            else { free(req->stop_seqs[0]); req->stop_seqs[0] = NULL; }
        } else if (doc.tokens[stop_tok].type == K3_JSON_ARRAY) {
            const size_t sn = doc.tokens[stop_tok].size;
            if (sn > ERGO_OPENAI_MAX_STOP_SEQS) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return fail(error, error_size, "at most %u stop sequences supported",
                            ERGO_OPENAI_MAX_STOP_SEQS);
            }
            for (size_t i = 0u; i < sn; i++) {
                const int32_t item = k3_json_array_get(&doc, stop_tok, i);
                char *ss = NULL;
                if (item < 0 || !k3_json_string_dup(&doc, item, &ss, error, error_size)) {
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "stop array elements must be strings");
                }
                if (ss[0] != '\0') req->stop_seqs[req->stop_count++] = ss;
                else free(ss);
            }
        } else {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'stop' must be string or array of strings");
        }
    }

    /* Optional tools array -> validate entries, extract declared function names,
     * and retain raw JSON slice for chat template rendering. */
    const int32_t tools_tok = k3_json_object_get(&doc, doc.root, "tools");
    if (tools_tok >= 0 && doc.tokens[tools_tok].type != K3_JSON_NULL) {
        if (doc.tokens[tools_tok].type != K3_JSON_ARRAY) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "'tools' must be an array");
        }
        const size_t tn = doc.tokens[tools_tok].size;
        if (tn > 0u) {
            req->tool_names = (char **)calloc(tn, sizeof(char *));
            if (!req->tool_names) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return fail(error, error_size, "OOM allocating tool_names");
            }
            for (size_t i = 0u; i < tn; i++) {
                const int32_t item = k3_json_array_get(&doc, tools_tok, i);
                if (item < 0 || doc.tokens[item].type != K3_JSON_OBJECT) {
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "tools[%zu] must be an object", i);
                }
                const int32_t ttype = k3_json_object_get(&doc, item, "type");
                if (ttype >= 0 && doc.tokens[ttype].type != K3_JSON_NULL &&
                    (doc.tokens[ttype].type != K3_JSON_STRING ||
                     !k3_json_string_equal(&doc, ttype, "function"))) {
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "tools[%zu] has unsupported type (only \"function\" supported)", i);
                }
                const int32_t fn_tok = k3_json_object_get(&doc, item, "function");
                int32_t name_parent = item;
                if (fn_tok >= 0 && doc.tokens[fn_tok].type != K3_JSON_NULL) {
                    if (doc.tokens[fn_tok].type != K3_JSON_OBJECT) {
                        k3_json_document_free(&doc);
                        ergo_openai_request_free(req);
                        return fail(error, error_size, "tools[%zu].function must be an object", i);
                    }
                    name_parent = fn_tok;
                }
                const int32_t name_tok = k3_json_object_get(&doc, name_parent, "name");
                char *tname = NULL;
                if (name_tok < 0 || doc.tokens[name_tok].type != K3_JSON_STRING ||
                    !k3_json_string_dup(&doc, name_tok, &tname, error, error_size) ||
                    tname[0] == '\0') {
                    free(tname);
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "tools[%zu] must declare a non-empty function name", i);
                }
                if (!req_track_str(req, tname)) {
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "OOM tracking tool name");
                }
                req->tool_names[req->tool_name_count++] = tname;
            }
            const size_t st = doc.tokens[tools_tok].start;
            const size_t en = doc.tokens[tools_tok].end;
            req->tools_json = (char *)malloc(en - st + 1u);
            if (!req->tools_json) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return fail(error, error_size, "OOM copying tools");
            }
            memcpy(req->tools_json, doc.source + st, en - st);
            req->tools_json[en - st] = '\0';
        }
    }

    /* Optional tool_choice: explicitly support "auto" and "none"; reject unsupported modes. */
    req->tool_choice = ERGO_TOOL_CHOICE_AUTO;
    const int32_t tc_tok = k3_json_object_get(&doc, doc.root, "tool_choice");
    if (tc_tok >= 0 && doc.tokens[tc_tok].type != K3_JSON_NULL) {
        if (doc.tokens[tc_tok].type == K3_JSON_STRING &&
            k3_json_string_equal(&doc, tc_tok, "auto")) {
            req->tool_choice = ERGO_TOOL_CHOICE_AUTO;
        } else if (doc.tokens[tc_tok].type == K3_JSON_STRING &&
                   k3_json_string_equal(&doc, tc_tok, "none")) {
            req->tool_choice = ERGO_TOOL_CHOICE_NONE;
        } else {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size,
                        "unsupported 'tool_choice' (only \"auto\" and \"none\" are supported)");
        }
    }

    /* Required messages array. */
    const int32_t msgs_tok = k3_json_object_get(&doc, doc.root, "messages");
    if (msgs_tok < 0 || doc.tokens[msgs_tok].type != K3_JSON_ARRAY ||
        doc.tokens[msgs_tok].size == 0u) {
        k3_json_document_free(&doc);
        ergo_openai_request_free(req);
        return fail(error, error_size, "'messages' must be a non-empty array");
    }
    const size_t mcount = doc.tokens[msgs_tok].size;
    req->messages = (ergo_chat_message *)calloc(mcount, sizeof(ergo_chat_message));
    if (!req->messages) {
        k3_json_document_free(&doc);
        ergo_openai_request_free(req);
        return fail(error, error_size, "OOM allocating messages");
    }
    req->message_count = mcount;

    for (size_t i = 0u; i < mcount; i++) {
        const int32_t mt = k3_json_array_get(&doc, msgs_tok, i);
        if (mt < 0 || doc.tokens[mt].type != K3_JSON_OBJECT) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "messages[%zu] must be an object", i);
        }
        const int32_t role_tok = k3_json_object_get(&doc, mt, "role");
        if (!parse_role(&doc, role_tok, &req->messages[i].role)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return fail(error, error_size, "messages[%zu] has missing or invalid role", i);
        }
        const int32_t content_tok = k3_json_object_get(&doc, mt, "content");
        char *cstr = NULL;
        if (!parse_content_field(&doc, content_tok, &cstr, error, error_size) ||
            !req_track_str(req, cstr)) {
            k3_json_document_free(&doc);
            ergo_openai_request_free(req);
            return false;
        }
        req->messages[i].content = cstr;

        const int32_t rc_tok = k3_json_object_get(&doc, mt, "reasoning_content");
        if (rc_tok >= 0 && doc.tokens[rc_tok].type == K3_JSON_STRING) {
            char *rstr = NULL;
            if (!k3_json_string_dup(&doc, rc_tok, &rstr, error, error_size) ||
                !req_track_str(req, rstr)) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return false;
            }
            req->messages[i].reasoning = rstr;
        }

        const int32_t tcid_tok = k3_json_object_get(&doc, mt, "tool_call_id");
        if (tcid_tok >= 0 && doc.tokens[tcid_tok].type == K3_JSON_STRING) {
            char *idstr = NULL;
            if (!k3_json_string_dup(&doc, tcid_tok, &idstr, error, error_size) ||
                !req_track_str(req, idstr)) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return false;
            }
            req->messages[i].tool_call_id = idstr;
        }

        const int32_t tcs_tok = k3_json_object_get(&doc, mt, "tool_calls");
        if (tcs_tok >= 0 && doc.tokens[tcs_tok].type == K3_JSON_ARRAY &&
            doc.tokens[tcs_tok].size > 0u) {
            const size_t tcn = doc.tokens[tcs_tok].size;
            ergo_chat_tool_call *tcs = (ergo_chat_tool_call *)calloc(tcn, sizeof *tcs);
            if (!tcs || !req_track_tcs(req, tcs)) {
                k3_json_document_free(&doc);
                ergo_openai_request_free(req);
                return fail(error, error_size, "OOM allocating tool_calls");
            }
            for (size_t j = 0u; j < tcn; j++) {
                const int32_t tco = k3_json_array_get(&doc, tcs_tok, j);
                if (tco < 0 || doc.tokens[tco].type != K3_JSON_OBJECT) {
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "tool_calls[%zu] must be object", j);
                }
                const int32_t idt = k3_json_object_get(&doc, tco, "id");
                if (idt >= 0 && doc.tokens[idt].type == K3_JSON_STRING) {
                    char *s = NULL;
                    if (!k3_json_string_dup(&doc, idt, &s, error, error_size) ||
                        !req_track_str(req, s)) {
                        k3_json_document_free(&doc);
                        ergo_openai_request_free(req);
                        return false;
                    }
                    tcs[j].id = s;
                }
                const int32_t fn = k3_json_object_get(&doc, tco, "function");
                const int32_t parent = (fn >= 0 && doc.tokens[fn].type == K3_JSON_OBJECT) ? fn : tco;
                const int32_t nt = k3_json_object_get(&doc, parent, "name");
                char *nstr = NULL;
                if (nt < 0 || !k3_json_string_dup(&doc, nt, &nstr, error, error_size) ||
                    !req_track_str(req, nstr)) {
                    k3_json_document_free(&doc);
                    ergo_openai_request_free(req);
                    return fail(error, error_size, "tool_calls[%zu] missing function.name", j);
                }
                tcs[j].name = nstr;
                const int32_t at = k3_json_object_get(&doc, parent, "arguments");
                if (at >= 0) {
                    char *astr = NULL;
                    if (doc.tokens[at].type == K3_JSON_STRING) {
                        if (!k3_json_string_dup(&doc, at, &astr, error, error_size) ||
                            !req_track_str(req, astr)) {
                            k3_json_document_free(&doc);
                            ergo_openai_request_free(req);
                            return false;
                        }
                    } else {
                        const size_t st = doc.tokens[at].start;
                        const size_t en = doc.tokens[at].end;
                        astr = (char *)malloc(en - st + 1u);
                        if (!astr) {
                            k3_json_document_free(&doc);
                            ergo_openai_request_free(req);
                            return false;
                        }
                        memcpy(astr, doc.source + st, en - st);
                        astr[en - st] = '\0';
                        if (!req_track_str(req, astr)) {
                            k3_json_document_free(&doc);
                            ergo_openai_request_free(req);
                            return false;
                        }
                    }
                    tcs[j].arguments = astr;
                }
            }
            req->messages[i].tool_calls = tcs;
            req->messages[i].tool_call_count = tcn;
        }
    }

    k3_json_document_free(&doc);
    return true;
}

/* Extract function name + raw JSON arguments string from an Ergo tool call JSON
 * like {"name":"get_weather","arguments":{"city":"NYC"}}. */
static bool extract_tool_call_fields(const char *tc_json,
                                     char      **out_name,
                                     char      **out_args)
{
    *out_name = NULL;
    *out_args = NULL;
    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    char dummy[64];
    if (!k3_json_parse(&doc, tc_json, strlen(tc_json), dummy, sizeof dummy) ||
        doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        *out_name = strdup("unknown");
        *out_args = strdup(tc_json ? tc_json : "{}");
        return *out_name && *out_args;
    }
    const int32_t nt = k3_json_object_get(&doc, doc.root, "name");
    if (nt >= 0 && doc.tokens[nt].type == K3_JSON_STRING) {
        (void)k3_json_string_dup(&doc, nt, out_name, dummy, sizeof dummy);
    }
    if (!*out_name) *out_name = strdup("unknown");

    const int32_t at = k3_json_object_get(&doc, doc.root, "arguments");
    if (at >= 0) {
        if (doc.tokens[at].type == K3_JSON_STRING) {
            (void)k3_json_string_dup(&doc, at, out_args, dummy, sizeof dummy);
        } else {
            const size_t st = doc.tokens[at].start;
            const size_t en = doc.tokens[at].end;
            *out_args = (char *)malloc(en - st + 1u);
            if (*out_args) {
                memcpy(*out_args, doc.source + st, en - st);
                (*out_args)[en - st] = '\0';
            }
        }
    }
    if (!*out_args) *out_args = strdup("{}");
    k3_json_document_free(&doc);
    return *out_name && *out_args;
}

bool ergo_openai_build_completion_json(const ergo_openai_completion *comp,
                                       char                        **out_json,
                                       size_t                       *out_size,
                                       char                         *error,
                                       size_t                        error_size)
{
    if (!comp || !out_json || !out_size) {
        return fail(error, error_size, "invalid completion build args");
    }
    strbuf sb = { NULL, 0u, 0u };
    bool ok = sb_puts(&sb, "{\"id\":") &&
              sb_append_json_str(&sb, comp->completion_id, strlen(comp->completion_id)) &&
              sb_printf(&sb, ",\"object\":\"chat.completion\",\"created\":%lld,\"model\":",
                        (long long)comp->created) &&
              sb_append_json_str(&sb, comp->model, strlen(comp->model)) &&
              sb_puts(&sb, ",\"system_fingerprint\":") &&
              sb_append_json_str(&sb, comp->system_fingerprint, strlen(comp->system_fingerprint)) &&
              sb_puts(&sb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (ok) {
        if (comp->content && comp->content_size > 0u) {
            ok = sb_append_json_str(&sb, comp->content, comp->content_size);
        } else if (comp->tool_call_count > 0u) {
            ok = sb_puts(&sb, "null");
        } else {
            ok = sb_puts(&sb, "\"\"");
        }
    }
    if (ok && comp->reasoning && comp->reasoning_size > 0u) {
        ok = sb_puts(&sb, ",\"reasoning_content\":") &&
             sb_append_json_str(&sb, comp->reasoning, comp->reasoning_size);
    }
    if (ok && comp->tool_call_count > 0u) {
        ok = sb_puts(&sb, ",\"tool_calls\":[");
        for (size_t i = 0u; ok && i < comp->tool_call_count; i++) {
            char *name = NULL, *args = NULL;
            if (!extract_tool_call_fields(comp->tool_call_jsons[i], &name, &args)) {
                ok = false;
                break;
            }
            if (i > 0u) ok = sb_puts(&sb, ",");
            ok = ok && sb_puts(&sb, "{\"id\":") &&
                 sb_append_call_id(&sb, comp->completion_id, i) &&
                 sb_puts(&sb, ",\"type\":\"function\",\"function\":{\"name\":") &&
                 sb_append_json_str(&sb, name, strlen(name)) &&
                 sb_puts(&sb, ",\"arguments\":") &&
                 sb_append_json_str(&sb, args, strlen(args)) &&
                 sb_puts(&sb, "}}");
            free(name);
            free(args);
        }
        ok = ok && sb_puts(&sb, "]");
    }
    ok = ok && sb_puts(&sb, "},\"finish_reason\":") &&
         sb_append_json_str(&sb, comp->finish_reason, strlen(comp->finish_reason)) &&
         sb_printf(&sb,
                   "}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,"
                   "\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}}}",
                   comp->prompt_tokens, comp->completion_tokens,
                   comp->prompt_tokens + comp->completion_tokens,
                   comp->cached_tokens);
    if (!ok) {
        free(sb.data);
        return fail(error, error_size, "OOM building completion JSON");
    }
    *out_json = sb.data;
    *out_size = sb.len;
    return true;
}

bool ergo_openai_build_sse_chunk(const char *completion_id,
                                 time_t      created,
                                 const char *model,
                                 const char *system_fingerprint,
                                 bool        include_role,
                                 const char *reasoning_delta,
                                 size_t      reasoning_len,
                                 const char *content_delta,
                                 size_t      content_len,
                                 const char *finish_reason,
                                 bool        include_usage,
                                 uint32_t    prompt_tokens,
                                 uint32_t    cached_tokens,
                                 uint32_t    completion_tokens,
                                 char      **out_frame,
                                 size_t     *out_size,
                                 char       *error,
                                 size_t      error_size)
{
    strbuf sb = { NULL, 0u, 0u };
    bool ok = sb_puts(&sb, "data: {\"id\":") &&
              sb_append_json_str(&sb, completion_id, strlen(completion_id)) &&
              sb_printf(&sb, ",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                        (long long)created) &&
              sb_append_json_str(&sb, model, strlen(model)) &&
              sb_puts(&sb, ",\"system_fingerprint\":") &&
              sb_append_json_str(&sb, system_fingerprint, strlen(system_fingerprint)) &&
              sb_puts(&sb, ",\"choices\":[{\"index\":0,\"delta\":{");
    bool need_comma = false;
    if (ok && include_role) {
        ok = sb_puts(&sb, "\"role\":\"assistant\"");
        need_comma = true;
    }
    if (ok && reasoning_delta && reasoning_len > 0u) {
        if (need_comma) ok = sb_puts(&sb, ",");
        ok = ok && sb_puts(&sb, "\"reasoning_content\":") &&
             sb_append_json_str(&sb, reasoning_delta, reasoning_len);
        need_comma = true;
    }
    if (ok && content_delta && content_len > 0u) {
        if (need_comma) ok = sb_puts(&sb, ",");
        ok = ok && sb_puts(&sb, "\"content\":") &&
             sb_append_json_str(&sb, content_delta, content_len);
    }
    ok = ok && sb_puts(&sb, "},\"finish_reason\":");
    if (ok) {
        ok = finish_reason ? sb_append_json_str(&sb, finish_reason, strlen(finish_reason))
                           : sb_puts(&sb, "null");
    }
    ok = ok && sb_puts(&sb, "}]");
    if (ok && include_usage) {
        ok = sb_printf(&sb,
                       ",\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,"
                       "\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}}",
                       prompt_tokens, completion_tokens,
                       prompt_tokens + completion_tokens, cached_tokens);
    }
    ok = ok && sb_puts(&sb, "}\n\n");
    if (!ok) {
        free(sb.data);
        return fail(error, error_size, "OOM building SSE chunk");
    }
    *out_frame = sb.data;
    *out_size = sb.len;
    return true;
}

bool ergo_openai_build_sse_tool_call_chunk(const char *completion_id,
                                           time_t      created,
                                           const char *model,
                                           const char *system_fingerprint,
                                           size_t      tool_index,
                                           const char *tool_call_json,
                                           char      **out_frame,
                                           size_t     *out_size,
                                           char       *error,
                                           size_t      error_size)
{
    char *name = NULL, *args = NULL;
    if (!extract_tool_call_fields(tool_call_json, &name, &args)) {
        return fail(error, error_size, "OOM extracting tool call");
    }
    strbuf sb = { NULL, 0u, 0u };
    bool ok = sb_puts(&sb, "data: {\"id\":") &&
              sb_append_json_str(&sb, completion_id, strlen(completion_id)) &&
              sb_printf(&sb, ",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                        (long long)created) &&
              sb_append_json_str(&sb, model, strlen(model)) &&
              sb_puts(&sb, ",\"system_fingerprint\":") &&
              sb_append_json_str(&sb, system_fingerprint, strlen(system_fingerprint)) &&
              sb_printf(&sb,
                        ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":"
                        "[{\"index\":%zu,\"id\":",
                        tool_index) &&
              sb_append_call_id(&sb, completion_id, tool_index) &&
              sb_puts(&sb, ",\"type\":\"function\",\"function\":{\"name\":") &&
              sb_append_json_str(&sb, name, strlen(name)) &&
              sb_puts(&sb, ",\"arguments\":") &&
              sb_append_json_str(&sb, args, strlen(args)) &&
              sb_puts(&sb, "}}]},\"finish_reason\":null}]}\n\n");
    free(name);
    free(args);
    if (!ok) {
        free(sb.data);
        return fail(error, error_size, "OOM building SSE tool_call chunk");
    }
    *out_frame = sb.data;
    *out_size = sb.len;
    return true;
}

bool ergo_openai_build_error_json(const char *type,
                                  const char *code,
                                  const char *message,
                                  char      **out_json,
                                  size_t     *out_size)
{
    strbuf sb = { NULL, 0u, 0u };
    bool ok = sb_puts(&sb, "{\"error\":{\"message\":") &&
              sb_append_json_str(&sb, message ? message : "error",
                                 message ? strlen(message) : 5u) &&
              sb_puts(&sb, ",\"type\":") &&
              sb_append_json_str(&sb, type ? type : "server_error",
                                 type ? strlen(type) : 12u) &&
              sb_puts(&sb, ",\"code\":") &&
              (code ? sb_append_json_str(&sb, code, strlen(code)) : sb_puts(&sb, "null")) &&
              sb_puts(&sb, "}}");
    if (!ok) {
        free(sb.data);
        return false;
    }
    *out_json = sb.data;
    *out_size = sb.len;
    return true;
}

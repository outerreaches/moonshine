#include "ds41_tokenizer.h"
#include "ds41_architecture.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); \
        return 1; \
    } \
} while (0)

static bool contains_id(const ergo_token_buffer *buf, uint32_t id)
{
    for (size_t i = 0u; i < buf->count; ++i) {
        if (buf->ids[i] == id) return true;
    }
    return false;
}

static bool append_dsml_invoke_tokens(const ds41_tokenizer *tok,
                                      ergo_token_buffer    *out,
                                      const char           *name,
                                      const char           *param_name,
                                      const char           *param_val,
                                      bool                  is_str,
                                      char                 *err,
                                      size_t                err_size)
{
    char buf[256];
    int n = snprintf(buf, sizeof(buf), " invoke name=\"%s\">\n<", name);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    if (!ergo_token_buffer_push(out, DS41_TOKEN_DSML)) return false;
    if (!ds41_tokenizer_encode(tok, buf, (size_t)n, out, err, err_size)) return false;
    if (!ergo_token_buffer_push(out, DS41_TOKEN_DSML)) return false;
    n = snprintf(buf, sizeof(buf), " parameter name=\"%s\" string=\"%s\">%s</",
                 param_name, is_str ? "true" : "false", param_val);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    if (!ds41_tokenizer_encode(tok, buf, (size_t)n, out, err, err_size)) return false;
    if (!ergo_token_buffer_push(out, DS41_TOKEN_DSML)) return false;
    if (!ds41_tokenizer_encode(tok, " parameter>\n</", 14u, out, err, err_size)) return false;
    if (!ergo_token_buffer_push(out, DS41_TOKEN_DSML)) return false;
    if (!ds41_tokenizer_encode(tok, " invoke>", 8u, out, err, err_size)) return false;
    return true;
}

static bool append_dsml_call_block(const ds41_tokenizer *tok,
                                   ergo_token_buffer    *out,
                                   const char           *name,
                                   const char           *param_name,
                                   const char           *param_val,
                                   bool                  is_str,
                                   bool                  close_block,
                                   char                 *err,
                                   size_t                err_size)
{
    if (!ds41_tokenizer_encode(tok, "<", 1u, out, err, err_size)) return false;
    if (!ergo_token_buffer_push(out, DS41_TOKEN_DSML)) return false;
    if (!ds41_tokenizer_encode(tok, " calls>\n<", 9u, out, err, err_size)) return false;
    if (!append_dsml_invoke_tokens(tok, out, name, param_name, param_val, is_str, err, err_size)) return false;
    if (close_block) {
        if (!ds41_tokenizer_encode(tok, "\n</", 3u, out, err, err_size)) return false;
        if (!ergo_token_buffer_push(out, DS41_TOKEN_DSML)) return false;
        if (!ds41_tokenizer_encode(tok, " calls>", 7u, out, err, err_size)) return false;
    }
    return true;
}

static int verify_stream_parity_case(const ds41_tokenizer *tok,
                                     const char           *label,
                                     const uint32_t       *ids,
                                     size_t                count,
                                     bool                  thinking_open,
                                     bool                  allow_tools,
                                     const char *const    *allowed_names,
                                     size_t                allowed_count,
                                     const char *const    *stop_seqs,
                                     size_t                stop_count,
                                     const char           *exp_reasoning,
                                     const char           *exp_content,
                                     size_t                exp_tc_count,
                                     const char           *exp_tc0,
                                     const char           *exp_finish)
{
    char err[256];
    ds41_stream_parser sp;
    if (!ds41_stream_parser_init(&sp, tok, thinking_open, allow_tools,
                                 allowed_names, allowed_count,
                                 stop_seqs, stop_count, err, sizeof(err))) {
        fprintf(stderr, "FAIL [%s]: parser_init: %s\n", label, err);
        return 1;
    }

    char *acc_r = (char *)calloc(1u, 1u);
    size_t acc_r_len = 0u;
    char *acc_c = (char *)calloc(1u, 1u);
    size_t acc_c_len = 0u;
    char **acc_tc = NULL;
    size_t acc_tc_n = 0u;

    for (size_t i = 0u; i < count && !sp.stopped; ++i) {
        ds41_stream_delta d;
        if (!ds41_stream_parser_push(&sp, ids[i], &d, err, sizeof(err))) {
            fprintf(stderr, "FAIL [%s]: push[%zu]: %s\n", label, i, err);
            goto fail;
        }
        if (d.reasoning_delta_len > 0u) {
            acc_r = (char *)realloc(acc_r, acc_r_len + d.reasoning_delta_len + 1u);
            memcpy(acc_r + acc_r_len, d.reasoning_delta, d.reasoning_delta_len);
            acc_r_len += d.reasoning_delta_len;
            acc_r[acc_r_len] = '\0';
        }
        if (d.content_delta_len > 0u) {
            acc_c = (char *)realloc(acc_c, acc_c_len + d.content_delta_len + 1u);
            memcpy(acc_c + acc_c_len, d.content_delta, d.content_delta_len);
            acc_c_len += d.content_delta_len;
            acc_c[acc_c_len] = '\0';
        }
        for (size_t j = 0u; j < d.tool_calls_delta_count; ++j) {
            acc_tc = (char **)realloc(acc_tc, (acc_tc_n + 1u) * sizeof(char *));
            acc_tc[acc_tc_n++] = strdup(d.tool_calls_delta[j]);
        }
    }
    {
        ds41_stream_delta d;
        if (!ds41_stream_parser_finish(&sp, &d, err, sizeof(err))) {
            fprintf(stderr, "FAIL [%s]: finish: %s\n", label, err);
            goto fail;
        }
        if (d.reasoning_delta_len > 0u) {
            acc_r = (char *)realloc(acc_r, acc_r_len + d.reasoning_delta_len + 1u);
            memcpy(acc_r + acc_r_len, d.reasoning_delta, d.reasoning_delta_len);
            acc_r_len += d.reasoning_delta_len;
            acc_r[acc_r_len] = '\0';
        }
        if (d.content_delta_len > 0u) {
            acc_c = (char *)realloc(acc_c, acc_c_len + d.content_delta_len + 1u);
            memcpy(acc_c + acc_c_len, d.content_delta, d.content_delta_len);
            acc_c_len += d.content_delta_len;
            acc_c[acc_c_len] = '\0';
        }
        for (size_t j = 0u; j < d.tool_calls_delta_count; ++j) {
            acc_tc = (char **)realloc(acc_tc, (acc_tc_n + 1u) * sizeof(char *));
            acc_tc[acc_tc_n++] = strdup(d.tool_calls_delta[j]);
        }
    }

    /* 1. Streamed deltas MUST match parser's final accumulated state byte-for-byte. */
    if (acc_r_len != sp.reasoning_size || memcmp(acc_r, sp.reasoning, acc_r_len) != 0 ||
        acc_c_len != sp.content_size || memcmp(acc_c, sp.content, acc_c_len) != 0 ||
        acc_tc_n != sp.tool_call_count) {
        fprintf(stderr, "FAIL [%s]: stream deltas diverged from parser state!\n", label);
        goto fail;
    }
    for (size_t j = 0u; j < acc_tc_n; ++j) {
        if (strcmp(acc_tc[j], sp.tool_call_jsons[j]) != 0) {
            fprintf(stderr, "FAIL [%s]: tool_call[%zu] diverged!\n", label, j);
            goto fail;
        }
    }

    /* 2. Buffered ds41_response_parse_filtered MUST also match byte-for-byte. */
    ergo_parsed_response resp;
    if (!ds41_response_parse_filtered(tok, ids, count, thinking_open, allow_tools,
                                      allowed_names, allowed_count,
                                      stop_seqs, stop_count, &resp, err, sizeof(err))) {
        fprintf(stderr, "FAIL [%s]: response_parse_filtered: %s\n", label, err);
        goto fail;
    }
    const bool buf_match =
        resp.reasoning_size == sp.reasoning_size &&
        memcmp(resp.reasoning, sp.reasoning, resp.reasoning_size) == 0 &&
        resp.content_size == sp.content_size &&
        memcmp(resp.content, sp.content, resp.content_size) == 0 &&
        resp.tool_call_count == sp.tool_call_count;
    ergo_parsed_response_free(&resp);
    if (!buf_match) {
        fprintf(stderr, "FAIL [%s]: response_parse_filtered diverged from stream parser!\n", label);
        goto fail;
    }

    /* 3. Verify expected semantic outputs. */
    if (exp_reasoning && strcmp(acc_r, exp_reasoning) != 0) {
        fprintf(stderr, "FAIL [%s]: reasoning='%s' expected='%s'\n", label, acc_r, exp_reasoning);
        goto fail;
    }
    if (exp_content && strcmp(acc_c, exp_content) != 0) {
        fprintf(stderr, "FAIL [%s]: content='%s' (len=%zu) expected='%s' (len=%zu)\n",
                label, acc_c, acc_c_len, exp_content, strlen(exp_content));
        goto fail;
    }
    if (acc_tc_n != exp_tc_count) {
        fprintf(stderr, "FAIL [%s]: tool_call_count=%zu expected=%zu\n", label, acc_tc_n, exp_tc_count);
        goto fail;
    }
    if (exp_tc0 && (acc_tc_n == 0u || strcmp(acc_tc[0], exp_tc0) != 0)) {
        fprintf(stderr, "FAIL [%s]: tc[0]='%s' expected='%s'\n",
                label, acc_tc_n ? acc_tc[0] : "(none)", exp_tc0);
        goto fail;
    }
    if (exp_finish && strcmp(sp.finish_reason, exp_finish) != 0) {
        fprintf(stderr, "FAIL [%s]: finish='%s' expected='%s'\n", label, sp.finish_reason, exp_finish);
        goto fail;
    }

    free(acc_r);
    free(acc_c);
    for (size_t j = 0u; j < acc_tc_n; ++j) free(acc_tc[j]);
    free(acc_tc);
    ds41_stream_parser_free(&sp);
    return 0;

fail:
    free(acc_r);
    free(acc_c);
    for (size_t j = 0u; j < acc_tc_n; ++j) free(acc_tc[j]);
    free(acc_tc);
    ds41_stream_parser_free(&sp);
    return 1;
}

int main(int argc, char **argv)
{
    char err[256];
    err[0] = '\0';

    /* Optional real-GGUF CLI check mode: ./test_ds41_tokenizer --gguf <path> <text> */
    if (argc >= 4 && strcmp(argv[1], "--gguf") == 0) {
        ds41_tokenizer *rtok = NULL;
        if (!ds41_tokenizer_create(&rtok, argv[2], err, sizeof(err))) {
            fprintf(stderr, "ds41_tokenizer_create failed: %s\n", err);
            return 1;
        }
        ergo_token_buffer ids = { NULL, 0u, 0u };
        if (!ds41_tokenizer_encode(rtok, argv[3], strlen(argv[3]), &ids, err, sizeof(err))) {
            fprintf(stderr, "encode failed: %s\n", err);
            ds41_tokenizer_destroy(rtok);
            return 1;
        }
        for (size_t i = 0u; i < ids.count; ++i) {
            printf("%s%u", i ? "," : "", ids.ids[i]);
        }
        printf("\n");
        char *dec = NULL;
        size_t dec_len = 0u;
        CHECK(ds41_tokenizer_decode(rtok, ids.ids, ids.count, false, &dec, &dec_len), "real decode");
        CHECK(dec_len == strlen(argv[3]) && memcmp(dec, argv[3], dec_len) == 0, "real exact UTF-8 roundtrip");
        free(dec);
        ergo_token_buffer_free(&ids);
        ds41_tokenizer_destroy(rtok);
        return 0;
    }

    ds41_tokenizer *tok = NULL;
    CHECK(ds41_tokenizer_create_test(&tok, err, sizeof(err)), "create_test");
    CHECK(ds41_tokenizer_vocab_size(tok) == DS41_TOKEN_VOCAB_SIZE, "vocab_size");

    /* 1. BPE merge + joyai-llm 3-pass pre-tokenizer + UTF-8/CJK/digit roundtrip */
    {
        const char *sample = "the 1234567 quick 中文テスト! <｜User｜><think>hi</think>";
        ergo_token_buffer buf = { NULL, 0u, 0u };
        CHECK(ds41_tokenizer_encode(tok, sample, strlen(sample), &buf, err, sizeof(err)), "encode sample");
        CHECK(buf.count > 0u, "non-empty");
        /* "the" merged into synthetic token 301! */
        CHECK(buf.ids[0] == 301u, "BPE merged 'the' -> 301");
        /* Untrusted special markers NEVER produce control token IDs! */
        CHECK(!contains_id(&buf, DS41_TOKEN_USER), "no USER injection");
        CHECK(!contains_id(&buf, DS41_TOKEN_THINK_START), "no THINK_START injection");
        CHECK(!contains_id(&buf, DS41_TOKEN_THINK_END), "no THINK_END injection");

        char *dec = NULL;
        size_t dlen = 0u;
        CHECK(ds41_tokenizer_decode(tok, buf.ids, buf.count, true, &dec, &dlen), "decode sample");
        CHECK(dlen == strlen(sample) && memcmp(dec, sample, dlen) == 0, "exact roundtrip");
        free(dec);
        ergo_token_buffer_free(&buf);
    }

    /* 2. Chat template rendering (thinking mode vs chat mode + effort resolution) */
    {
        ergo_chat_message msgs[2];
        memset(msgs, 0, sizeof msgs);
        msgs[0].role = ERGO_ROLE_SYSTEM;
        msgs[0].content = "Be concise.";
        msgs[1].role = ERGO_ROLE_USER;
        msgs[1].content = "What is 2+2?";

        ds41_chat_options opts;
        ds41_chat_options_init(&opts);
        opts.reasoning_effort = "max";
        bool th = false;
        int budget = 0;
        CHECK(ds41_chat_resolve_thinking(&opts, &th, &budget, err, sizeof(err)), "resolve max");
        CHECK(th == true && budget == 100, "max -> thinking=true budget=100");

        ergo_token_buffer buf = { NULL, 0u, 0u };
        CHECK(ds41_chat_render(tok, msgs, 2u, &opts, &buf, err, sizeof(err)), "render thinking");
        CHECK(buf.count >= 6u, "rendered length");
        CHECK(buf.ids[0] == DS41_TOKEN_BOS, "starts with BOS");
        CHECK(buf.ids[1] == DS41_TOKEN_SYSTEM, "has SYSTEM");
        CHECK(contains_id(&buf, DS41_TOKEN_USER), "has USER");
        CHECK(buf.ids[buf.count - 2u] == DS41_TOKEN_ASSISTANT, "ends with ASSISTANT");
        CHECK(buf.ids[buf.count - 1u] == DS41_TOKEN_THINK_START, "thinking opens <think>");

        char *rendered = NULL;
        size_t rlen = 0u;
        CHECK(ds41_tokenizer_decode(tok, buf.ids, buf.count, false, &rendered, &rlen), "decode chat");
        CHECK(strstr(rendered, "Reasoning Effort: 100") != NULL, "contains effort 100");
        CHECK(strstr(rendered, "Be concise.") != NULL, "contains system");
        CHECK(strstr(rendered, "What is 2+2?") != NULL, "contains user");
        free(rendered);
        ergo_token_buffer_free(&buf);

        /* Non-thinking chat mode via reasoning_effort="none" */
        ds41_chat_options_init(&opts);
        opts.reasoning_effort = "none";
        CHECK(ds41_chat_resolve_thinking(&opts, &th, &budget, err, sizeof(err)), "resolve none");
        CHECK(th == false && budget == 75, "none -> thinking=false");
        CHECK(ds41_chat_render(tok, msgs, 2u, &opts, &buf, err, sizeof(err)), "render chat");
        CHECK(buf.ids[buf.count - 2u] == DS41_TOKEN_ASSISTANT, "chat ends with ASSISTANT");
        CHECK(buf.ids[buf.count - 1u] == DS41_TOKEN_THINK_END, "chat appends </think>");
        ergo_token_buffer_free(&buf);
    }

    /* 3. Response parser: thinking + content + DSML tool calls + EOS */
    {
        ergo_token_buffer gen = { NULL, 0u, 0u };
        CHECK(ds41_tokenizer_encode(tok, "Let me check.", 13u, &gen, err, sizeof(err)), "enc r");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_THINK_END), "push </think>");
        CHECK(ds41_tokenizer_encode(tok, "Calling tool.\n\n<", 16u, &gen, err, sizeof(err)), "enc c");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml1");
        CHECK(ds41_tokenizer_encode(tok, " calls>\n<", 9u, &gen, err, sizeof(err)), "enc calls");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml2");
        CHECK(ds41_tokenizer_encode(tok, " invoke name=\"get_weather\">\n<", 29u, &gen, err, sizeof(err)), "enc inv");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml3");
        CHECK(ds41_tokenizer_encode(tok, " parameter name=\"city\" string=\"true\">Paris</", 44u, &gen, err, sizeof(err)), "enc p1");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml4");
        CHECK(ds41_tokenizer_encode(tok, " parameter>\n<", 13u, &gen, err, sizeof(err)), "enc p1e");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml5");
        CHECK(ds41_tokenizer_encode(tok, " parameter name=\"days\" string=\"false\">3</", 41u, &gen, err, sizeof(err)), "enc p2");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml6");
        CHECK(ds41_tokenizer_encode(tok, " parameter>\n</", 14u, &gen, err, sizeof(err)), "enc p2e");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml7");
        CHECK(ds41_tokenizer_encode(tok, " invoke>\n</", 11u, &gen, err, sizeof(err)), "enc ie");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "dsml8");
        CHECK(ds41_tokenizer_encode(tok, " calls>", 7u, &gen, err, sizeof(err)), "enc ce");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "eos");

        ergo_parsed_response resp;
        CHECK(ds41_response_parse(tok, gen.ids, gen.count, true, &resp, err, sizeof(err)), "parse resp");
        CHECK(resp.stopped_on_eos == true, "stopped on eos");
        CHECK(resp.reasoning && strcmp(resp.reasoning, "Let me check.") == 0, "reasoning exact");
        CHECK(resp.content && strcmp(resp.content, "Calling tool.") == 0, "content trimmed exact");
        CHECK(resp.tool_call_count == 1u, "1 tool call");
        CHECK(strcmp(resp.tool_call_jsons[0],
                     "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"days\":3}}") == 0,
              "tool call json exact");
        ergo_parsed_response_free(&resp);
        ergo_token_buffer_free(&gen);
    }

    /* 3b. Token-aware DSML parser edge cases: literal text, truncated block, bad JSON, parse_tools=false */
    {
        /* (a) Literal "｜DSML｜" text with ZERO DS41_TOKEN_DSML control tokens -> preserved as content, 0 calls! */
        const char *lit = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>\n"
                          "<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke name=\"weather\">\n"
                          "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>\n"
                          "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>";
        ergo_token_buffer gen = { NULL, 0u, 0u };
        CHECK(ds41_tokenizer_encode(tok, lit, strlen(lit), &gen, err, sizeof(err)), "enc literal dsml");
        CHECK(!contains_id(&gen, DS41_TOKEN_DSML), "literal text has 0 DSML control tokens");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "eos");
        ergo_parsed_response resp;
        CHECK(ds41_response_parse_ex(tok, gen.ids, gen.count, false, true, &resp, err, sizeof(err)), "parse literal");
        CHECK(resp.tool_call_count == 0u, "literal markup produces 0 tool calls");
        CHECK(resp.content && resp.content_size == strlen(lit) && memcmp(resp.content, lit, resp.content_size) == 0,
              "literal markup preserved verbatim as text");
        ergo_parsed_response_free(&resp);
        ergo_token_buffer_free(&gen);

        /* (b) Complete inner invoke, outer </｜DSML｜ calls> cut off (truncated by length) -> 0 calls! */
        CHECK(ds41_tokenizer_encode(tok, "<", 1u, &gen, err, sizeof(err)), "t1");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "t2");
        CHECK(ds41_tokenizer_encode(tok, " calls>\n<", 9u, &gen, err, sizeof(err)), "t3");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "t4");
        CHECK(ds41_tokenizer_encode(tok, " invoke name=\"weather\">\n</", 26u, &gen, err, sizeof(err)), "t5");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "t6");
        CHECK(ds41_tokenizer_encode(tok, " invoke>", 8u, &gen, err, sizeof(err)), "t7");
        CHECK(ds41_response_parse_ex(tok, gen.ids, gen.count, false, true, &resp, err, sizeof(err)), "parse trunc");
        CHECK(resp.stopped_on_eos == false, "truncated has no eos");
        CHECK(resp.tool_call_count == 0u, "truncated block emits 0 tool calls");
        ergo_parsed_response_free(&resp);

        /* Close the block -> now 1 valid call when parse_tools=true, 0 calls when parse_tools=false! */
        CHECK(ds41_tokenizer_encode(tok, "\n</", 3u, &gen, err, sizeof(err)), "t8");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "t9");
        CHECK(ds41_tokenizer_encode(tok, " calls>", 7u, &gen, err, sizeof(err)), "t10");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "t11");
        CHECK(ds41_response_parse_ex(tok, gen.ids, gen.count, false, true, &resp, err, sizeof(err)), "parse closed");
        CHECK(resp.tool_call_count == 1u, "closed block with tools=true emits 1 call");
        ergo_parsed_response_free(&resp);
        CHECK(ds41_response_parse_ex(tok, gen.ids, gen.count, false, false, &resp, err, sizeof(err)), "parse no-tools");
        CHECK(resp.tool_call_count == 0u, "closed block with tools=false emits 0 calls");
        ergo_parsed_response_free(&resp);
        ergo_token_buffer_free(&gen);

        /* (c) Closed block with invalid non-string JSON argument -> 0 calls! */
        CHECK(ds41_tokenizer_encode(tok, "<", 1u, &gen, err, sizeof(err)), "b1");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "b2");
        CHECK(ds41_tokenizer_encode(tok, " calls>\n<", 9u, &gen, err, sizeof(err)), "b3");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "b4");
        CHECK(ds41_tokenizer_encode(tok, " invoke name=\"weather\">\n<", 25u, &gen, err, sizeof(err)), "b5");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "b6");
        CHECK(ds41_tokenizer_encode(tok, " parameter name=\"days\" string=\"false\">{bad_json</", 49u, &gen, err, sizeof(err)), "b7");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "b8");
        CHECK(ds41_tokenizer_encode(tok, " parameter>\n</", 14u, &gen, err, sizeof(err)), "b9");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "b10");
        CHECK(ds41_tokenizer_encode(tok, " invoke>\n</", 11u, &gen, err, sizeof(err)), "b11");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "b12");
        CHECK(ds41_tokenizer_encode(tok, " calls>", 7u, &gen, err, sizeof(err)), "b13");
        CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "b14");
        CHECK(ds41_response_parse_ex(tok, gen.ids, gen.count, false, true, &resp, err, sizeof(err)), "parse bad arg");
        CHECK(resp.tool_call_count == 0u, "invalid JSON argument emits 0 calls");
        ergo_parsed_response_free(&resp);
        ergo_token_buffer_free(&gen);
    }

    /* 3c. Multi-turn assistant tool_calls history rendering (strings, numbers, nested objects, multiple calls) */
    {
        ergo_chat_tool_call tcs[2];
        memset(tcs, 0, sizeof tcs);
        tcs[0].id = "call_0";
        tcs[0].name = "weather";
        tcs[0].arguments = "{\"city\":\"Tokyo\",\"days\":3}";
        tcs[1].id = "call_1";
        tcs[1].name = "geo";
        tcs[1].arguments = "{\"loc\":{\"city\":\"Osaka\",\"zip\":530},\"metric\":true}";

        ergo_chat_message msgs[4];
        memset(msgs, 0, sizeof msgs);
        msgs[0].role = ERGO_ROLE_USER;
        msgs[0].content = "Weather and coords?";
        msgs[1].role = ERGO_ROLE_ASSISTANT;
        msgs[1].tool_calls = tcs;
        msgs[1].tool_call_count = 2u;
        msgs[2].role = ERGO_ROLE_TOOL;
        msgs[2].content = "20 C";
        msgs[3].role = ERGO_ROLE_TOOL;
        msgs[3].content = "34.7N,135.5E";

        ds41_chat_options opts;
        ds41_chat_options_init(&opts);
        opts.reasoning_effort = "none";
        ergo_token_buffer prompt = { NULL, 0u, 0u };
        CHECK(ds41_chat_render(tok, msgs, 4u, &opts, &prompt, err, sizeof(err)), "render multi-call tool history");
        char *txt = NULL;
        size_t tlen = 0u;
        CHECK(ds41_tokenizer_decode(tok, prompt.ids, prompt.count, false, &txt, &tlen), "decode tool history");
        CHECK(strstr(txt, "parameter name=\"city\" string=\"true\">Tokyo</") != NULL, "has city=Tokyo");
        CHECK(strstr(txt, "parameter name=\"days\" string=\"false\">3</") != NULL, "has days=3");
        CHECK(strstr(txt, "parameter name=\"loc\" string=\"false\">{\"city\":\"Osaka\",\"zip\":530}</") != NULL,
              "has nested loc object");
        CHECK(strstr(txt, "parameter name=\"metric\" string=\"false\">true</") != NULL, "has metric=true");
        CHECK(strstr(txt, "<tool_result>20 C</tool_result>") != NULL, "has tool result 1");
        CHECK(strstr(txt, "<tool_result>34.7N,135.5E</tool_result>") != NULL, "has tool result 2");
        free(txt);

        /* Also verify roundtrip: parsed assistant tool calls match original calls! */
        size_t asst_pos = 0u;
        for (size_t i = 0u; i < prompt.count; ++i) {
            if (prompt.ids[i] == DS41_TOKEN_ASSISTANT) { asst_pos = i + 2u; break; } /* after </think> */
        }
        ergo_parsed_response rt;
        CHECK(ds41_response_parse_ex(tok, prompt.ids + asst_pos, prompt.count - asst_pos,
                                     false, true, &rt, err, sizeof(err)), "roundtrip parse rendered tool calls");
        CHECK(rt.tool_call_count == 2u, "roundtrip parsed 2 calls");
        CHECK(strcmp(rt.tool_call_jsons[0], "{\"name\":\"weather\",\"arguments\":{\"city\":\"Tokyo\",\"days\":3}}") == 0,
              "roundtrip call 0 exact");
        CHECK(strcmp(rt.tool_call_jsons[1], "{\"name\":\"geo\",\"arguments\":{\"loc\":{\"city\":\"Osaka\",\"zip\":530},\"metric\":true}}") == 0,
              "roundtrip call 1 exact");
        ergo_parsed_response_free(&rt);
        ergo_token_buffer_free(&prompt);
    }

    /* 3d. Unified incremental stream-vs-buffered parity tests (High #1 + High #2 regressions) */
    {
        const char *allow_weather[1] = { "weather" };
        const char *exp_weather_json = "{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}";

        /* (1) Complete declared tool call */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(append_dsml_call_block(tok, &gen, "weather", "city", "Paris", true, true, err, sizeof(err)), "d1");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d1 eos");
            CHECK(verify_stream_parity_case(tok, "complete", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            "", "", 1u, exp_weather_json, "tool_calls") == 0, "complete");
            /* Same tokens with allow_tools=false (omitted / empty tools / tool_choice=none) -> 0 calls */
            CHECK(verify_stream_parity_case(tok, "tool_choice_none", gen.ids, gen.count, false, false,
                                            NULL, 0u, NULL, 0u,
                                            "", NULL, 0u, NULL, "stop") == 0, "tool_choice_none");
            ergo_token_buffer_free(&gen);
        }

        /* (2) Truncated block (no </DSML calls>, no EOS) -> 0 calls, finish="length" */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(append_dsml_call_block(tok, &gen, "weather", "city", "Paris", true, false, err, sizeof(err)), "d2");
            CHECK(verify_stream_parity_case(tok, "truncated", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            "", "", 0u, NULL, "length") == 0, "truncated");
            ergo_token_buffer_free(&gen);
        }

        /* (3) Undeclared tool name ("calendar" when only "weather" declared) -> 0 calls, finish="stop" */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(append_dsml_call_block(tok, &gen, "calendar", "city", "Paris", true, true, err, sizeof(err)), "d3");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d3 eos");
            CHECK(verify_stream_parity_case(tok, "undeclared_name", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            "", "", 0u, NULL, "stop") == 0, "undeclared_name");
            ergo_token_buffer_free(&gen);
        }

        /* (4) Mixed declared + undeclared in one block -> only declared "weather" emitted */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(ds41_tokenizer_encode(tok, "<", 1u, &gen, err, sizeof(err)), "d4a");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "d4b");
            CHECK(ds41_tokenizer_encode(tok, " calls>\n<", 9u, &gen, err, sizeof(err)), "d4c");
            CHECK(append_dsml_invoke_tokens(tok, &gen, "calendar", "city", "Rome", true, err, sizeof(err)), "d4d");
            CHECK(ds41_tokenizer_encode(tok, "\n<", 2u, &gen, err, sizeof(err)), "d4e");
            CHECK(append_dsml_invoke_tokens(tok, &gen, "weather", "city", "Paris", true, err, sizeof(err)), "d4f");
            CHECK(ds41_tokenizer_encode(tok, "\n</", 3u, &gen, err, sizeof(err)), "d4g");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "d4h");
            CHECK(ds41_tokenizer_encode(tok, " calls>", 7u, &gen, err, sizeof(err)), "d4i");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d4j");
            CHECK(verify_stream_parity_case(tok, "mixed_declared", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            "", "", 1u, exp_weather_json, "tool_calls") == 0, "mixed_declared");
            ergo_token_buffer_free(&gen);
        }

        /* (5) Already thinking (thinking_open=true, no </think>) -> 0 calls, content="" */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(append_dsml_call_block(tok, &gen, "weather", "city", "Paris", true, true, err, sizeof(err)), "d5");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d5 eos");
            CHECK(verify_stream_parity_case(tok, "already_thinking", gen.ids, gen.count, true, true,
                                            allow_weather, 1u, NULL, 0u,
                                            NULL, "", 0u, NULL, "stop") == 0, "already_thinking");
            ergo_token_buffer_free(&gen);
        }

        /* (6) Generated <think> start when thinking_open=false -> DSML inside <think> NEVER dispatches! */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_THINK_START), "d6 ts");
            CHECK(append_dsml_call_block(tok, &gen, "weather", "city", "Paris", true, true, err, sizeof(err)), "d6 blk");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_THINK_END), "d6 te");
            CHECK(ds41_tokenizer_encode(tok, "Done", 4u, &gen, err, sizeof(err)), "d6 done");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d6 eos");
            CHECK(verify_stream_parity_case(tok, "generated_think_start", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            NULL, "Done", 0u, NULL, "stop") == 0, "generated_think_start");
            ergo_token_buffer_free(&gen);
        }

        /* (7) Reopened <think> mid-answer -> DSML inside 2nd <think> NEVER dispatches! */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(ds41_tokenizer_encode(tok, "r1", 2u, &gen, err, sizeof(err)), "d7 r1");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_THINK_END), "d7 te1");
            CHECK(ds41_tokenizer_encode(tok, "Hi", 2u, &gen, err, sizeof(err)), "d7 hi");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_THINK_START), "d7 ts2");
            CHECK(append_dsml_call_block(tok, &gen, "weather", "city", "Paris", true, true, err, sizeof(err)), "d7 blk");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_THINK_END), "d7 te2");
            CHECK(ds41_tokenizer_encode(tok, "Bye", 3u, &gen, err, sizeof(err)), "d7 bye");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d7 eos");
            CHECK(verify_stream_parity_case(tok, "reopened_think", gen.ids, gen.count, true, true,
                                            allow_weather, 1u, NULL, 0u,
                                            NULL, "HiBye", 0u, NULL, "stop") == 0, "reopened_think");
            ergo_token_buffer_free(&gen);
        }

        /* (8) Prefix 10 spaces split across tokens before DSML -> content="ok" (2 B) in BOTH stream and buffered! */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(ds41_tokenizer_encode(tok, "ok", 2u, &gen, err, sizeof(err)), "d8 ok");
            CHECK(ds41_tokenizer_encode(tok, "    ", 4u, &gen, err, sizeof(err)), "d8 sp1");
            CHECK(ds41_tokenizer_encode(tok, "      ", 6u, &gen, err, sizeof(err)), "d8 sp2");
            CHECK(append_dsml_call_block(tok, &gen, "weather", "city", "Paris", true, true, err, sizeof(err)), "d8 blk");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d8 eos");
            CHECK(verify_stream_parity_case(tok, "prefix_10_spaces", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            "", "ok", 1u, exp_weather_json, "tool_calls") == 0, "prefix_10_spaces");
            ergo_token_buffer_free(&gen);
        }

        /* (9) False start "<" + DSML + " foo" recovers prefix whitespace + text cleanly */
        {
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(ds41_tokenizer_encode(tok, "ok   <", 6u, &gen, err, sizeof(err)), "d9 pre");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_DSML), "d9 dsml");
            CHECK(ds41_tokenizer_encode(tok, " foo", 4u, &gen, err, sizeof(err)), "d9 foo");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d9 eos");
            CHECK(verify_stream_parity_case(tok, "false_start_dsml", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, NULL, 0u,
                                            "", "ok   < foo", 0u, NULL, "stop") == 0, "false_start_dsml");
            ergo_token_buffer_free(&gen);
        }

        /* (10) Stop sequence split across tokens (with trailing whitespace before stop) */
        {
            const char *stops[1] = { "WORLD" };
            ergo_token_buffer gen = { NULL, 0u, 0u };
            CHECK(ds41_tokenizer_encode(tok, "Hello   WO", 10u, &gen, err, sizeof(err)), "d10a");
            CHECK(ds41_tokenizer_encode(tok, "RLD!", 4u, &gen, err, sizeof(err)), "d10b");
            CHECK(ergo_token_buffer_push(&gen, DS41_TOKEN_EOS), "d10c");
            CHECK(verify_stream_parity_case(tok, "split_stop_seq", gen.ids, gen.count, false, true,
                                            allow_weather, 1u, stops, 1u,
                                            "", "Hello   ", 0u, NULL, "stop") == 0, "split_stop_seq");
            ergo_token_buffer_free(&gen);
        }
    }

    /* 4. Multimodal image marker splice into embd_overrides */
    {
        float dummy_img[3u * DS41_HIDDEN_SIZE];
        memset(dummy_img, 0, sizeof dummy_img);
        const float *imgs[1] = { dummy_img };
        const uint32_t counts[1] = { 3u };
        ergo_chat_message msg;
        memset(&msg, 0, sizeof msg);
        msg.role = ERGO_ROLE_USER;
        msg.content = "Look: <__DS41_IMG_0> nice!";
        ds41_chat_options opts;
        ds41_chat_options_init(&opts);
        opts.enable_thinking = false;
        opts.thinking_explicit = true;
        opts.image_marker_prefix = "<__DS41_IMG_";
        opts.image_embds_f32 = imgs;
        opts.image_token_counts = counts;
        opts.image_count = 1u;

        ergo_token_buffer buf = { NULL, 0u, 0u };
        const float **overrides = NULL;
        CHECK(ds41_chat_render_mm(tok, &msg, 1u, &opts, &buf, &overrides, err, sizeof(err)), "render_mm");
        CHECK(overrides != NULL, "overrides non-null");
        size_t n_vis = 0u;
        for (size_t i = 0u; i < buf.count; ++i) {
            if (overrides[i] != NULL) {
                CHECK(overrides[i] == dummy_img + n_vis * DS41_HIDDEN_SIZE, "vis ptr aligned");
                n_vis++;
            }
        }
        CHECK(n_vis == 3u, "3 vision tokens spliced");
        free((void *)overrides);
        ergo_token_buffer_free(&buf);
    }

    ds41_tokenizer_destroy(tok);
    printf("test_ds41_tokenizer: OK\n");
    return 0;
}

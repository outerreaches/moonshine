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

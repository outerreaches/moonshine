#include "ergo_openai.h"

#include "k3_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail_count = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);         \
            fail_count++;                                                     \
        }                                                                     \
    } while (0)

int main(void)
{
    char err[256];
    ergo_openai_request req;

    /* 1. Rich OpenAI request with content-parts, tool_calls, tools, stop, chat_template_kwargs. */
    const char *good =
        "{"
        "\"model\":\"Amazon-FMR/Ergo\","
        "\"stream\":true,"
        "\"max_completion_tokens\":256,"
        "\"temperature\":0.6,"
        "\"top_p\":0.9,"
        "\"top_k\":40,"
        "\"seed\":42,"
        "\"stop\":[\"END\",\"DONE\"],"
        "\"chat_template_kwargs\":{\"enable_thinking\":false},"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"add\",\"parameters\":{}}}],"
        "\"messages\":["
        "  {\"role\":\"system\",\"content\":\"Be concise.\"},"
        "  {\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Hello \"},{\"type\":\"text\",\"text\":\"Ergo\"}]},"
        "  {\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"think\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"add\",\"arguments\":\"{\\\"a\\\":1}\"}}]},"
        "  {\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"2\"}"
        "]"
        "}";
    CHECK(ergo_openai_parse_request(good, strlen(good), 1024u, 8192u, &req, err, sizeof err),
          "parse valid rich request");
    CHECK(req.stream == true, "stream == true");
    CHECK(req.max_tokens == 256u, "max_tokens == 256");
    CHECK(req.enable_thinking == false, "enable_thinking == false");
    CHECK(req.has_seed && req.seed == 42u, "seed == 42");
    CHECK(req.stop_count == 2u && strcmp(req.stop_seqs[0], "END") == 0, "stop seqs");
    CHECK(req.tools_json != NULL && strstr(req.tools_json, "\"add\"") != NULL, "tools_json");
    CHECK(req.tool_name_count == 1u && req.tool_names != NULL &&
          strcmp(req.tool_names[0], "add") == 0, "declared tool name parsed");
    CHECK(req.tool_choice == ERGO_TOOL_CHOICE_AUTO, "default tool_choice == auto");
    CHECK(req.message_count == 4u, "4 messages");
    CHECK(req.messages[1].role == ERGO_ROLE_USER &&
          strcmp(req.messages[1].content, "Hello Ergo") == 0,
          "content parts concatenated");
    CHECK(req.messages[2].tool_call_count == 1u &&
          strcmp(req.messages[2].tool_calls[0].name, "add") == 0 &&
          strcmp(req.messages[2].reasoning, "think") == 0,
          "assistant reasoning + tool call");
    CHECK(req.messages[3].role == ERGO_ROLE_TOOL &&
          strcmp(req.messages[3].tool_call_id, "c1") == 0,
          "tool message");
    ergo_openai_request_free(&req);

    /* 1b. tool_choice ("auto", "none", null) and declared tools[] extraction. */
    {
        const char *tc_none =
            "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\"}},"
            "{\"function\":{\"name\":\"calc\"}}],"
            "\"tool_choice\":\"none\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        CHECK(ergo_openai_parse_request(tc_none, strlen(tc_none), 1024u, 8192u, &req, err, sizeof err),
              "parse tool_choice=none");
        CHECK(req.tool_choice == ERGO_TOOL_CHOICE_NONE, "tool_choice == none");
        CHECK(req.tool_name_count == 2u &&
              strcmp(req.tool_names[0], "weather") == 0 &&
              strcmp(req.tool_names[1], "calc") == 0,
              "2 declared tool names extracted");
        ergo_openai_request_free(&req);

        const char *tc_auto =
            "{\"tools\":[],\"tool_choice\":\"auto\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        CHECK(ergo_openai_parse_request(tc_auto, strlen(tc_auto), 1024u, 8192u, &req, err, sizeof err),
              "parse empty tools + tool_choice=auto");
        CHECK(req.tool_choice == ERGO_TOOL_CHOICE_AUTO, "tool_choice == auto");
        CHECK(req.tool_name_count == 0u && req.tools_json == NULL, "empty tools -> 0 names");
        ergo_openai_request_free(&req);

        const char *tc_null =
            "{\"tools\":null,\"tool_choice\":null,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        CHECK(ergo_openai_parse_request(tc_null, strlen(tc_null), 1024u, 8192u, &req, err, sizeof err),
              "parse null tools + null tool_choice");
        CHECK(req.tool_choice == ERGO_TOOL_CHOICE_AUTO && req.tool_name_count == 0u,
              "null tools/tool_choice defaults");
        ergo_openai_request_free(&req);
    }

    /* 2. Negative tests: multimodal part, invalid role, empty messages, bad sampler, bad tools/tool_choice. */
    const char *bad_cases[12] = {
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]}",
        "{\"messages\":[{\"role\":\"bogus\",\"content\":\"hi\"}]}",
        "{\"messages\":[]}",
        "{\"temperature\":-0.1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"top_p\":0.0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tool_choice\":\"required\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"add\"}},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tool_choice\":\"bogus\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tool_choice\":123,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tools\":[{}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tools\":[{\"type\":\"code_interpreter\",\"function\":{\"name\":\"x\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
    };
    for (int i = 0; i < 12; i++) {
        CHECK(!ergo_openai_parse_request(bad_cases[i], strlen(bad_cases[i]),
                                         1024u, 8192u, &req, err, sizeof err),
              "invalid request must be rejected");
    }

    /* 3. Non-streaming completion JSON + SSE chunk + SSE tool-call chunk must be valid JSON. */
    const char *tcs[1] = { "{\"name\":\"add\",\"arguments\":{\"a\":1,\"b\":2}}" };
    ergo_openai_completion comp;
    memset(&comp, 0, sizeof comp);
    comp.completion_id = "chatcmpl-1";
    comp.created = 1700000000;
    comp.model = ERGO_OPENAI_MODEL_ID;
    comp.system_fingerprint = "moonshine-ergo-mzg2";
    comp.finish_reason = "tool_calls";
    comp.reasoning = "Let me add.";
    comp.reasoning_size = strlen(comp.reasoning);
    comp.tool_call_jsons = tcs;
    comp.tool_call_count = 1u;
    comp.prompt_tokens = 100u;
    comp.cached_tokens = 80u;
    comp.completion_tokens = 12u;

    char *json = NULL;
    size_t jsz = 0u;
    CHECK(ergo_openai_build_completion_json(&comp, &json, &jsz, err, sizeof err),
          "build completion json");
    CHECK(strstr(json, "\"id\":\"call_chatcmpl-1_0\"") != NULL,
          "completion JSON tool_call id scoped by completion_id");
    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    CHECK(k3_json_parse(&doc, json, jsz, err, sizeof err), "completion json parses cleanly");
    k3_json_document_free(&doc);
    free(json);

    char *sse = NULL;
    size_t ssz = 0u;
    CHECK(ergo_openai_build_sse_chunk("chatcmpl-1", 1700000000, ERGO_OPENAI_MODEL_ID,
                                      "fp", true, "r", 1u, "c", 1u, NULL, false,
                                      0u, 0u, 0u, &sse, &ssz, err, sizeof err),
          "build sse chunk");
    CHECK(strncmp(sse, "data: {", 7u) == 0 && ssz > 10u &&
          strcmp(sse + ssz - 2u, "\n\n") == 0,
          "sse framing exact");
    memset(&doc, 0, sizeof doc);
    CHECK(k3_json_parse(&doc, sse + 6u, ssz - 8u, err, sizeof err), "sse json parses cleanly");
    k3_json_document_free(&doc);
    free(sse);

    CHECK(ergo_openai_build_sse_tool_call_chunk("chatcmpl-2", 1700000000,
                                                ERGO_OPENAI_MODEL_ID, "fp", 0u,
                                                tcs[0], &sse, &ssz, err, sizeof err),
          "build sse tool_call chunk");
    CHECK(strstr(sse, "\"id\":\"call_chatcmpl-2_0\"") != NULL,
          "sse tool_call id scoped by completion_id and distinct across turns");
    memset(&doc, 0, sizeof doc);
    CHECK(k3_json_parse(&doc, sse + 6u, ssz - 8u, err, sizeof err), "sse tc json parses cleanly");
    k3_json_document_free(&doc);
    free(sse);

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_openai: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_openai: OK\n");
    return 0;
}

#ifndef ERGO_TOKENIZER_H
#define ERGO_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native C SentencePiece-BPE tokenizer and injection-safe chat renderer/parser
 * for Amazon-FMR/Ergo (ErgoTokenizer, loaded from tokenizer.json).
 *
 * Key invariants verified against HuggingFace tokenizers 0.23.3 & chat_template.jinja:
 *   - Normalizer: Replace(" ", "\xe2\x96\x81") only; pre_tokenizer: None.
 *   - 144 non-special added tokens (normalized=true: \n runs, ▁ runs, \t runs,
 *     HTML tags, <mask>, <start_of_turn>, etc.) matched leftmost-longest after
 *     normalization, splitting gaps for rank-ordered BPE with <0x00>..<0xFF>
 *     byte fallback (IDs 249..504).
 *   - 105 special tokens (IDs 0..3, 7..105, 247..248) are NEVER matched inside
 *     ordinary text (sanitize_control_tokens / split_special_tokens); structural
 *     control markers are emitted directly by token ID during chat rendering.
 */

enum {
    ERGO_TOKEN_PAD = 0,
    ERGO_TOKEN_EOS = 1,
    ERGO_TOKEN_BOS = 2,
    ERGO_TOKEN_UNK = 3,
    ERGO_TOKEN_MASK = 4,
    ERGO_TOKEN_CTRL0 = 7,    /* turn open: Label<ctrl0>... */
    ERGO_TOKEN_CTRL1 = 8,    /* reasoning open */
    ERGO_TOKEN_CTRL2 = 9,    /* reasoning close */
    ERGO_TOKEN_CTRL3 = 10,   /* tool call open */
    ERGO_TOKEN_CTRL4 = 11,   /* tool call close */
    ERGO_TOKEN_CTRL99 = 247,
    ERGO_TOKEN_CTRL100 = 248, /* turn close / generation EOS */
    ERGO_TOKEN_BYTE_BASE = 249, /* <0x00>.. <0xFF> = 249..504 */
    ERGO_TOKEN_VOCAB_SIZE = 262144
};

#define ERGO_DEFAULT_SYSTEM_PROMPT \
    "You are Ergo, a model built by Amazon. You are a helpful agent that is " \
    "good at everything. Do not present yourself as a real human being; act " \
    "as a helpful assistant."

typedef struct ergo_tokenizer ergo_tokenizer;

typedef struct {
    uint32_t *ids;
    size_t    count;
    size_t    capacity;
} ergo_token_buffer;

bool ergo_tokenizer_create(ergo_tokenizer **out, const char *root,
                           char *error, size_t error_size);

bool ergo_tokenizer_create_file(ergo_tokenizer **out, const char *path,
                                char *error, size_t error_size);

/* Parse an in-memory tokenizer.json; if strict_ergo is false, relaxes the
 * 262,144 vocab size requirement for portable model-free unit tests. */
bool ergo_tokenizer_create_json(ergo_tokenizer **out, const char *json,
                                size_t json_size, bool strict_ergo,
                                char *error, size_t error_size);

void ergo_tokenizer_destroy(ergo_tokenizer *tok);
void ergo_token_buffer_free(ergo_token_buffer *buf);

uint32_t ergo_tokenizer_vocab_size(const ergo_tokenizer *tok);

/* Append token IDs for ordinary text (special tokens are never matched). */
bool ergo_tokenizer_encode(const ergo_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size);

/* Append one raw token ID directly (e.g., <ctrl0>, <ctrl100>). */
bool ergo_token_buffer_push(ergo_token_buffer *buf, uint32_t id);

/* Decoded raw bytes of one token (with ▁ -> ' ' and <0xXX> -> byte already
 * applied). Special tokens return their spelling and set *is_special = true. */
bool ergo_tokenizer_piece(const ergo_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special);

/* Decode a sequence of token IDs into a malloc'd NUL-terminated buffer. */
bool ergo_tokenizer_decode(const ergo_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size);

typedef enum {
    ERGO_ROLE_SYSTEM = 0,
    ERGO_ROLE_DEVELOPER,
    ERGO_ROLE_USER,
    ERGO_ROLE_ASSISTANT,
    ERGO_ROLE_TOOL,
    ERGO_ROLE_FUNCTION
} ergo_chat_role;

typedef struct {
    const char *id;        /* optional; used for positional tool-result ordering */
    const char *name;      /* required function name */
    const char *arguments; /* raw JSON string, or NULL/"" for "{}" */
} ergo_chat_tool_call;

typedef struct {
    ergo_chat_role             role;
    const char                *content;         /* may be empty or NULL */
    const char                *reasoning;       /* assistant only; NULL for empty */
    const ergo_chat_tool_call *tool_calls;      /* assistant only */
    size_t                     tool_call_count;
    const char                *tool_call_id;    /* tool/function only */
} ergo_chat_message;

typedef struct {
    const char *tools_json;           /* OpenAI "tools" JSON array, or NULL */
    bool        add_generation_prompt;
    bool        enable_thinking;      /* default true; false appends <ctrl2> */
} ergo_chat_options;

/*
 * Render a chat conversation into token IDs following chat_template.jinja
 * exactly while emitting <ctrl0>..<ctrl4>, <ctrl100> directly by ID so user
 * or tool text can never inject control tokens.
 */
bool ergo_chat_render(const ergo_tokenizer   *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const ergo_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size);

typedef struct {
    char  *reasoning;
    size_t reasoning_size;
    char  *content;
    size_t content_size;
    char **tool_call_jsons;
    size_t tool_call_count;
    bool   stopped_on_eos;
} ergo_parsed_response;

void ergo_parsed_response_free(ergo_parsed_response *resp);

/*
 * Parse generated token IDs produced after the generation prompt
 * (`\nAssistant<ctrl0><ctrl1>` when thinking_open=true, or
 *  `\nAssistant<ctrl0><ctrl1><ctrl2>` when thinking_open=false).
 * Stops at <ctrl100> or <eos>. Fails closed on malformed control framing.
 */
bool ergo_response_parse(const ergo_tokenizer *tok,
                         const uint32_t       *ids,
                         size_t                count,
                         bool                  thinking_open,
                         ergo_parsed_response *out,
                         char                 *error,
                         size_t                error_size);

#ifdef __cplusplus
}
#endif

#endif

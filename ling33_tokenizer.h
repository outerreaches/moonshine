#ifndef LING33_TOKENIZER_H
#define LING33_TOKENIZER_H

#include "ergo_tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native C ByteLevel BPE tokenizer (NFC normalizer + ICU regex split + GPT-2 BPE)
 * and injection-safe official Bailing V3 chat template renderer for
 * inclusionAI/Ling-3.3-flash (loaded directly from Hugging Face tokenizer.json).
 *
 * Verified invariants from Ling-3.3-flash/tokenizer.json:
 *   - Base BPE vocab: 156,891 (IDs 0..156890), merges: 156,635.
 *   - Added tokens: 288 (IDs 156891..157178); model embedding table padded to 157,184.
 *   - Normalizer: Unicode NFC.
 *   - Pre-tokenizer: 1-pass Isolated ICU regex split + ByteLevel (add_prefix_space=false).
 *   - Structural/control tokens (<role>, </role>, <|role_end|>, <think>, </think>,
 *     <tool_call>, ...) emitted directly by ID during chat rendering and never matched
 *     inside untrusted user/tool content.
 */

typedef struct ling33_tokenizer ling33_tokenizer;

bool ling33_tokenizer_create_file(ling33_tokenizer **out,
                                  const char        *tokenizer_json_path,
                                  char              *error,
                                  size_t             error_size);

bool ling33_tokenizer_create_json(ling33_tokenizer **out,
                                  const char        *json,
                                  size_t             json_size,
                                  bool               strict_ling33,
                                  char              *error,
                                  size_t             error_size);

/* Minimal synthetic tokenizer in memory for weight-free portable CPU tests. */
bool ling33_tokenizer_create_test(ling33_tokenizer **out,
                                  char              *error,
                                  size_t             error_size);

void     ling33_tokenizer_destroy(ling33_tokenizer *tok);
uint32_t ling33_tokenizer_vocab_size(const ling33_tokenizer *tok);

/* Encode untrusted UTF-8 text (NFC + ICU regex + ByteLevel BPE; never matches added tokens). */
bool ling33_tokenizer_encode(const ling33_tokenizer *tok,
                             const char             *text,
                             size_t                  text_size,
                             ergo_token_buffer      *out,
                             char                   *error,
                             size_t                  error_size);

/* Raw UTF-8 bytes for one token ID (sets *is_special for added/control tokens). */
bool ling33_tokenizer_piece(const ling33_tokenizer *tok,
                            uint32_t                id,
                            const uint8_t         **bytes,
                            size_t                 *size,
                            bool                   *is_special);

/* Decode a token ID sequence into a malloc-allocated NUL-terminated UTF-8 string. */
bool ling33_tokenizer_decode(const ling33_tokenizer *tok,
                             const uint32_t         *ids,
                             size_t                  count,
                             bool                    skip_special,
                             char                  **text,
                             size_t                 *text_size);

typedef struct {
    const char *role;              /* "system", "user", "assistant", "tool" */
    const char *content;           /* UTF-8 text (may be NULL) */
    size_t      content_size;
    const char *reasoning_content; /* optional assistant thinking text (may be NULL) */
    size_t      reasoning_size;
} ling33_chat_message;

typedef struct {
    bool enable_thinking;       /* default: true ("detailed thinking on" + \n<think>) */
    bool preserve_thinking;     /* default: true */
    bool add_generation_prompt; /* default: true */
} ling33_chat_options;

/* Render official Bailing V3 chat template directly into token IDs (injection-safe). */
bool ling33_tokenizer_render_chat(const ling33_tokenizer    *tok,
                                  const ling33_chat_message *messages,
                                  size_t                     message_count,
                                  const ling33_chat_options *opts,
                                  ergo_token_buffer         *out,
                                  char                      *error,
                                  size_t                     error_size);

typedef struct {
    bool        enable_thinking;       /* default: true */
    bool        preserve_thinking;     /* default: true */
    bool        add_generation_prompt; /* default: true */
    const char *tools_json;            /* optional compact JSON array of tool objects */
} ling33_openai_chat_options;

void ling33_openai_chat_options_init(ling33_openai_chat_options *opts);

/* Render OpenAI chat messages (with optional tools, assistant tool_calls replay, and
 * batched tool observations) into Bailing V3 token IDs matching chat_template.jinja. */
bool ling33_chat_render_openai(const ling33_tokenizer           *tok,
                               const ergo_chat_message          *messages,
                               size_t                            message_count,
                               const ling33_openai_chat_options *opts,
                               ergo_token_buffer                *out,
                               char                             *error,
                               size_t                            error_size);

/* ---------------- Incremental Token-Aware Response Parser ---------------- */

typedef enum {
    LING33_PARSE_THINK     = 0,
    LING33_PARSE_ANSWER    = 1,
    LING33_PARSE_TOOL_CALL = 2,
    LING33_PARSE_DONE      = 3
} ling33_parse_state;

typedef struct {
    const char        *reasoning_delta;
    size_t             reasoning_delta_len;
    const char        *content_delta;
    size_t             content_delta_len;
    const char *const *tool_calls_delta;
    size_t             tool_calls_delta_count;
} ling33_stream_delta;

typedef struct {
    const ling33_tokenizer *tok;
    bool                    allow_tools;
    const char *const      *allowed_tool_names;
    size_t                  allowed_tool_count;
    const char             *tools_json; /* borrowed from current request, optional */
    const char *const      *stop_seqs;
    size_t                  stop_count;
    size_t                  max_stop_len;

    ling33_parse_state      state;
    bool                    stopped;
    bool                    finalized;
    bool                    stopped_on_eos;
    bool                    stopped_on_stop_seq;
    const char             *finish_reason; /* "stop", "length", or "tool_calls" */

    /* Final accumulated outputs (identical to concatenation of emitted deltas). */
    char                   *reasoning;
    size_t                  reasoning_size;
    size_t                  reasoning_cap;
    size_t                  reasoning_emitted;

    char                   *content;
    size_t                  content_size;
    size_t                  content_cap;
    size_t                  content_emitted;

    char                  **tool_call_jsons;
    size_t                  tool_call_count;
    size_t                  tool_calls_emitted;

    /* Staging buffers for stop-sequence & UTF-8 safe streaming. */
    char                   *pending_reason;
    size_t                  pending_reason_len;
    size_t                  pending_reason_cap;

    char                   *pending_answer;
    size_t                  pending_answer_len;
    size_t                  pending_answer_cap;

    /* Token buffer for active <tool_call>...</tool_call> span. */
    uint32_t               *tool_toks;
    size_t                  tool_tok_count;
    size_t                  tool_tok_cap;
} ling33_stream_parser;

bool ling33_stream_parser_init(ling33_stream_parser   *p,
                               const ling33_tokenizer *tok,
                               bool                    thinking_open,
                               bool                    allow_tools,
                               const char *const      *allowed_tool_names,
                               size_t                  allowed_tool_count,
                               const char *const      *stop_seqs,
                               size_t                  stop_count,
                               char                   *error,
                               size_t                  error_size);

void ling33_stream_parser_free(ling33_stream_parser *p);

bool ling33_stream_parser_push(ling33_stream_parser *p,
                               uint32_t              token_id,
                               ling33_stream_delta  *delta_opt,
                               char                 *error,
                               size_t                error_size);

bool ling33_stream_parser_finish(ling33_stream_parser *p,
                                 ling33_stream_delta  *delta_opt,
                                 char                 *error,
                                 size_t                error_size);

#ifdef __cplusplus
}
#endif

#endif

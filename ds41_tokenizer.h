#ifndef DS41_TOKENIZER_H
#define DS41_TOKENIZER_H

#include "ergo_tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native C GPT-2 byte-level BPE tokenizer (joyai-llm / deepseek3-llm 3-pass
 * ICU pre-tokenizer), injection-safe DeepSeek-V4.1 official chat template
 * renderer, and DSML/thinking response parser, loaded directly from
 * DeepSeek-V4.1-Flash-1214 GGUF metadata.
 *
 * Verified invariants from DeepSeek-V4.1-Flash-1214-Static-Q8_0.gguf:
 *   - Vocab size: 129,280 (127,997 normal, 1,278 control, 5 user-defined).
 *   - Merges: 127,741 rank-ordered GPT-2 BPE merges.
 *   - Special / control IDs emitted directly by ID (never matched in untrusted
 *     user/tool text during chat rendering).
 */

enum {
    DS41_TOKEN_BOS             = 0u,      /* <｜begin▁of▁sentence｜> */
    DS41_TOKEN_EOS             = 1u,      /* <｜end▁of▁sentence｜> */
    DS41_TOKEN_PAD             = 2u,      /* <｜▁pad▁｜> */
    DS41_TOKEN_SYSTEM          = 128799u, /* <｜System｜> (also DSpark mask token) */
    DS41_TOKEN_USER            = 128803u, /* <｜User｜> */
    DS41_TOKEN_ASSISTANT       = 128804u, /* <｜Assistant｜> */
    DS41_TOKEN_EOT             = 128805u, /* <|EOT|> */
    DS41_TOKEN_THINK_START     = 128821u, /* <think> */
    DS41_TOKEN_THINK_END       = 128822u, /* </think> */
    DS41_TOKEN_DSML            = 128825u, /* ｜DSML｜ */
    DS41_TOKEN_LATEST_REMINDER = 128828u, /* <｜latest_reminder｜> */
    DS41_TOKEN_VOCAB_SIZE      = 129280u
};

typedef struct ds41_tokenizer ds41_tokenizer;

/* Load DS4.1 tokenizer directly from a Static-Q8_0 or Shard-1 GGUF file. */
bool ds41_tokenizer_create(ds41_tokenizer **out,
                           const char      *gguf_path,
                           char            *error,
                           size_t           error_size);

/* Build a minimal synthetic tokenizer in memory for portable model-free CPU tests. */
bool ds41_tokenizer_create_test(ds41_tokenizer **out,
                                char            *error,
                                size_t           error_size);

void ds41_tokenizer_destroy(ds41_tokenizer *tok);

uint32_t ds41_tokenizer_vocab_size(const ds41_tokenizer *tok);

/* Encode ordinary UTF-8 text via joyai-llm 3-pass pre-tokenizer + GPT-2 BPE merges.
 * Never matches control/special tokens inside untrusted text. */
bool ds41_tokenizer_encode(const ds41_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size);

/* Raw decoded UTF-8 bytes for one token ID (special tokens return their spelling
 * and set *is_special = true). */
bool ds41_tokenizer_piece(const ds41_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special);

/* Decode a token ID sequence into a malloc-allocated NUL-terminated buffer. */
bool ds41_tokenizer_decode(const ds41_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size);

typedef struct {
    const char             *tools_json;          /* OpenAI "tools" JSON array, or NULL */
    const char             *reasoning_effort;    /* "none"/"low"/"high"(default)/"max" or "1".."100" */
    const char             *response_format_json;/* optional JSON schema string, or NULL */
    bool                    enable_thinking;     /* true = thinking mode (default), false = chat mode */
    bool                    thinking_explicit;   /* true if caller explicitly set enable_thinking */
    bool                    drop_thinking;       /* default true (disabled when tools present) */
    bool                    add_generation_prompt; /* default true */
    /* Optional multimodal image splice table (NULL/0 for text-only conversations). */
    const char             *image_marker_prefix; /* Private per-request marker prefix, or NULL */
    const float *const     *image_embds_f32;     /* [image_count] F32 [n_tokens, 5120] arrays */
    const uint32_t         *image_token_counts;  /* [image_count] vision token counts */
    size_t                  image_count;
} ds41_chat_options;

void ds41_chat_options_init(ds41_chat_options *opts);

/* Resolve whether thinking mode is active and the numeric budget [1..100]. */
bool ds41_chat_resolve_thinking(const ds41_chat_options *opts,
                                bool                    *out_thinking,
                                int                     *out_budget,
                                char                    *error,
                                size_t                   error_size);

/* Render an OpenAI chat conversation into DS4.1 token IDs following the official
 * DeepSeek-V4.1 chat template, emitting control tokens directly by ID. */
bool ds41_chat_render(const ds41_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const ds41_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size);

/* Multimodal chat renderer: identical to ds41_chat_render, and when
 * out_embd_overrides_opt != NULL, allocates an array of out->count F32 [5120] row
 * pointers (caller frees the outer pointer array) aligned 1:1 with out->ids:
 * NULL for text/control tokens and &image_embds_f32[k][j * 5120] for vision rows. */
bool ds41_chat_render_mm(const ds41_tokenizer    *tok,
                         const ergo_chat_message *messages,
                         size_t                   message_count,
                         const ds41_chat_options *options,
                         ergo_token_buffer       *out,
                         const float           ***out_embd_overrides_opt,
                         char                    *error,
                         size_t                   error_size);

/* Incremental token-aware response state machine shared by BOTH buffered JSON
 * and SSE streaming transports:
 *   - tracks <think> (128821) and </think> (128822) transitions regardless of
 *     initial thinking_open (including generated or reopened reasoning spans);
 *     DSML tokens inside reasoning never trigger tool dispatch
 *   - accepts <｜DSML｜ calls>...</｜DSML｜ calls> ONLY in the answer state when
 *     allow_tools=true and delimited by real DS41_TOKEN_DSML (128825) control
 *     tokens, validating closed tags, JSON arguments, and optional declared tool
 *     allow-list (allowed_tool_names != NULL)
 *   - enforces stop sequences and UTF-8 delta framing identically across JSON
 *     and SSE. */
typedef enum {
    DS41_PARSE_THINK  = 0,
    DS41_PARSE_ANSWER = 1,
    DS41_PARSE_DSML   = 2,
    DS41_PARSE_DONE   = 3
} ds41_parse_state;

typedef struct {
    const char        *reasoning_delta;
    size_t             reasoning_delta_len;
    const char        *content_delta;
    size_t             content_delta_len;
    const char *const *tool_calls_delta;
    size_t             tool_calls_delta_count;
} ds41_stream_delta;

typedef struct {
    const ds41_tokenizer *tok;
    bool                  allow_tools;
    const char *const    *allowed_tool_names; /* NULL = allow any valid name */
    size_t                allowed_tool_count;
    const char *const    *stop_seqs;
    size_t                stop_count;
    size_t                max_stop_len;

    ds41_parse_state      state;
    bool                  stopped;
    bool                  finalized;
    bool                  stopped_on_eos;
    bool                  stopped_on_stop_seq;
    const char           *finish_reason; /* "stop", "length", or "tool_calls" */

    /* Final accumulated outputs (identical to concatenation of emitted deltas). */
    char                 *reasoning;
    size_t                reasoning_size;
    size_t                reasoning_cap;
    size_t                reasoning_emitted;

    char                 *content;
    size_t                content_size;
    size_t                content_cap;
    size_t                content_emitted;

    char                **tool_call_jsons;
    size_t                tool_call_count;
    size_t                tool_calls_emitted;

    /* Internal staging buffers. */
    char                 *pending_reason;
    size_t                pending_reason_len;
    size_t                pending_reason_cap;

    char                 *pending_answer;
    size_t                pending_answer_len;
    size_t                pending_answer_cap;

    char                 *dsml_raw;
    uint8_t              *dsml_ctrl;
    size_t                dsml_len;
    size_t                dsml_cap;
    size_t                dsml_first_ctrl_end;
} ds41_stream_parser;

bool ds41_stream_parser_init(ds41_stream_parser   *p,
                             const ds41_tokenizer *tok,
                             bool                  thinking_open,
                             bool                  allow_tools,
                             const char *const    *allowed_tool_names,
                             size_t                allowed_tool_count,
                             const char *const    *stop_seqs,
                             size_t                stop_count,
                             char                 *error,
                             size_t                error_size);

void ds41_stream_parser_free(ds41_stream_parser *p);

bool ds41_stream_parser_push(ds41_stream_parser *p,
                             uint32_t            token_id,
                             ds41_stream_delta  *delta_opt,
                             char               *error,
                             size_t              error_size);

bool ds41_stream_parser_finish(ds41_stream_parser *p,
                               ds41_stream_delta  *delta_opt,
                               char               *error,
                               size_t              error_size);

/* Full batch parser driven by ds41_stream_parser (with optional declared-tool
 * allow-list and stop sequences). */
bool ds41_response_parse_filtered(const ds41_tokenizer *tok,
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
                                  size_t                error_size);

/* Shorthand for ds41_response_parse_filtered(..., NULL, 0, NULL, 0, ...). */
bool ds41_response_parse_ex(const ds41_tokenizer *tok,
                            const uint32_t       *ids,
                            size_t                count,
                            bool                  thinking_open,
                            bool                  parse_tools,
                            ergo_parsed_response *out,
                            char                 *error,
                            size_t                error_size);

/* Shorthand for ds41_response_parse_ex(..., parse_tools=true, ...). */
bool ds41_response_parse(const ds41_tokenizer *tok,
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

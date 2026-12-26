#ifndef HY41_TOKENIZER_H
#define HY41_TOKENIZER_H

#include "ergo_tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native C ByteLevel BPE tokenizer, injection-safe official chat template
 * renderer, and incremental token-aware thinking + tool-call response parser
 * for Tencent Hy4.1-flash (loaded directly from Hugging Face tokenizer.json).
 *
 * Verified invariants from tencent/Hy4.1-flash/tokenizer.json & chat_template.jinja:
 *   - Vocab size: 120,832 (120,000 ByteLevel BPE + 832 added tokens 120000..120831).
 *   - Merges: 119,744 rank-ordered GPT-2 byte-level BPE merges.
 *   - Pre-tokenizer: 3-pass Isolated ICU regex split + ByteLevel (add_prefix_space=false).
 *   - Special/structural tokens emitted directly by ID during chat rendering and
 *     never matched inside untrusted user/tool content.
 */

enum {
    HY41_TOKEN_START           = 120000u, /* <｜hy_start:opensource｜> */
    HY41_TOKEN_MIDDLE          = 120001u, /* <｜hy_middle:opensource｜> */
    HY41_TOKEN_PAD             = 120002u, /* <｜hy_pad:opensource｜> */
    HY41_TOKEN_FIM_HOLE        = 120003u, /* <｜hy_fim▁hole｜> */
    HY41_TOKEN_FIM_BEGIN       = 120004u, /* <｜hy_fim▁begin｜> */
    HY41_TOKEN_FIM_END         = 120005u, /* <｜hy_fim▁end｜> */
    HY41_TOKEN_EOT             = 120008u, /* <｜hy_EOT｜> */
    HY41_TOKEN_DFLY_MASK       = 120009u, /* <｜hy_place▁holder▁no▁120009｜> */
    HY41_TOKEN_END             = 120025u, /* <｜hy_end:opensource｜> */
    HY41_TOKEN_THINK_BEGIN     = 120029u, /* <think:opensource> */
    HY41_TOKEN_THINK_END       = 120030u, /* </think:opensource> */
    HY41_TOKEN_TOOLCALL_BEGIN  = 120033u, /* <tool_call:opensource> */
    HY41_TOKEN_TOOLCALL_END    = 120034u, /* </tool_call:opensource> */
    HY41_TOKEN_TOOLCALLS_BEGIN = 120035u, /* <tool_calls:opensource> */
    HY41_TOKEN_TOOLCALLS_END   = 120036u, /* </tool_calls:opensource> */
    HY41_TOKEN_TOOLRESP_BEGIN  = 120037u, /* <tool_response:opensource> */
    HY41_TOKEN_TOOLRESP_END    = 120038u, /* </tool_response:opensource> */
    HY41_TOKEN_REASONING_MODE  = 120039u, /* <｜reasoning_mode:opensource｜> */
    HY41_TOKEN_ARGKEY_BEGIN    = 120040u, /* <arg_key:opensource> */
    HY41_TOKEN_ARGKEY_END      = 120041u, /* </arg_key:opensource> */
    HY41_TOKEN_ARGVAL_BEGIN    = 120042u, /* <arg_value:opensource> */
    HY41_TOKEN_ARGVAL_END      = 120043u, /* </arg_value:opensource> */
    HY41_TOKEN_IMG_START       = 120118u, /* <｜hy_image▁start:opensource｜> */
    HY41_TOKEN_IMG_END         = 120119u, /* <｜hy_image▁end:opensource｜> */
    HY41_TOKEN_IMG_PAD         = 120120u, /* <｜hy_image▁pad:opensource｜> */
    HY41_TOKEN_IMG_NEWLINE     = 120121u, /* <｜hy_image▁newline:opensource｜> */
    HY41_TOKEN_VID_START       = 120122u, /* <｜hy_video▁start:opensource｜> */
    HY41_TOKEN_VID_END         = 120123u, /* <｜hy_video▁end:opensource｜> */
    HY41_TOKEN_VID_PAD         = 120124u, /* <｜hy_video▁pad:opensource｜> */
    HY41_TOKEN_VOCAB_SIZE      = 120832u
};

/* Shared EOS/EOT stop-token check used by both the stream parser and DFly2.1 worker. */
static inline bool hy41_token_is_stop(uint32_t token_id)
{
    return token_id == HY41_TOKEN_END || token_id == HY41_TOKEN_EOT;
}

typedef struct hy41_tokenizer hy41_tokenizer;

/* Load directly from a Hugging Face tokenizer.json file. */
bool hy41_tokenizer_create_file(hy41_tokenizer **out,
                                const char      *tokenizer_json_path,
                                char            *error,
                                size_t           error_size);

/* Parse from an in-memory tokenizer.json buffer. */
bool hy41_tokenizer_create_json(hy41_tokenizer **out,
                                const char      *json,
                                size_t           json_size,
                                bool             strict_hy41,
                                char            *error,
                                size_t           error_size);

/* Build a minimal synthetic tokenizer in memory for portable weight-free CPU tests. */
bool hy41_tokenizer_create_test(hy41_tokenizer **out,
                                char            *error,
                                size_t           error_size);

void     hy41_tokenizer_destroy(hy41_tokenizer *tok);
uint32_t hy41_tokenizer_vocab_size(const hy41_tokenizer *tok);

/* Encode ordinary UTF-8 text via Hy4.1 3-pass ICU pre-tokenizer + GPT-2 ByteLevel BPE.
 * Never matches special/added tokens inside untrusted text. */
bool hy41_tokenizer_encode(const hy41_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size);

/* Raw decoded UTF-8 bytes for one token ID (added tokens return their spelling
 * and set *is_special = true for added/control tokens). */
bool hy41_tokenizer_piece(const hy41_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special);

/* Decode a token ID sequence into a malloc-allocated NUL-terminated buffer. */
bool hy41_tokenizer_decode(const hy41_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size);

typedef struct {
    const char *tools_json;             /* OpenAI "tools" JSON array, or NULL */
    const char *reasoning_effort;       /* "high" (default) or "no_think" */
    bool        preserved_thinking;     /* default: false when no tools, true when tools */
    bool        preserved_thinking_set; /* true if caller explicitly set preserved_thinking */
    bool        add_generation_prompt;  /* default: true */
    bool        raw_last_assistant;     /* default: false */
    bool        add_vision_id;          /* default: false */
    /* Optional multimodal image splice table (NULL/0 for text-only conversations). */
    const char             *image_marker_prefix;
    const float *const     *image_embds_f32;     /* [image_count] F32 [n_tokens, 3072] */
    const uint32_t         *image_token_counts;  /* [image_count] vision token counts */
    size_t                  image_count;
} hy41_chat_options;

void hy41_chat_options_init(hy41_chat_options *opts);

/* Resolve reasoning_effort ("high" vs "no_think") and preserved_thinking flag. */
bool hy41_chat_resolve_mode(const hy41_chat_options *opts,
                            bool                    *out_thinking,
                            bool                    *out_preserved,
                            char                    *error,
                            size_t                   error_size);

/* Render an OpenAI chat conversation into Hy4.1 token IDs matching chat_template.jinja. */
bool hy41_chat_render(const hy41_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const hy41_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size);

/* Multimodal chat renderer: identical to hy41_chat_render, and optionally outputs
 * 1:1 F32 [3072] embedding override pointers for image pad tokens. */
bool hy41_chat_render_mm(const hy41_tokenizer    *tok,
                         const ergo_chat_message *messages,
                         size_t                   message_count,
                         const hy41_chat_options *options,
                         ergo_token_buffer       *out,
                         const float           ***out_embd_overrides_opt,
                         char                    *error,
                         size_t                   error_size);

/* ---------------- Incremental Token-Aware Response Parser ---------------- */

typedef enum {
    HY41_PARSE_THINK  = 0,
    HY41_PARSE_ANSWER = 1,
    HY41_PARSE_TOOLS  = 2,
    HY41_PARSE_DONE   = 3
} hy41_parse_state;

typedef struct {
    const char        *reasoning_delta;
    size_t             reasoning_delta_len;
    const char        *content_delta;
    size_t             content_delta_len;
    const char *const *tool_calls_delta;
    size_t             tool_calls_delta_count;
} hy41_stream_delta;

typedef struct {
    const hy41_tokenizer *tok;
    bool                  allow_tools;
    const char *const    *allowed_tool_names;
    size_t                allowed_tool_count;
    const char *const    *stop_seqs;
    size_t                stop_count;
    size_t                max_stop_len;

    hy41_parse_state      state;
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

    /* Staging buffers for stop-sequence/UTF-8 safe streaming. */
    char                 *pending_reason;
    size_t                pending_reason_len;
    size_t                pending_reason_cap;

    char                 *pending_answer;
    size_t                pending_answer_len;
    size_t                pending_answer_cap;

    /* Token buffer for active <tool_calls:opensource>...</tool_calls:opensource> span. */
    uint32_t             *tool_toks;
    size_t                tool_tok_count;
    size_t                tool_tok_cap;
} hy41_stream_parser;

bool hy41_stream_parser_init(hy41_stream_parser   *p,
                             const hy41_tokenizer *tok,
                             bool                  thinking_open,
                             bool                  allow_tools,
                             const char *const    *allowed_tool_names,
                             size_t                allowed_tool_count,
                             const char *const    *stop_seqs,
                             size_t                stop_count,
                             char                 *error,
                             size_t                error_size);

void hy41_stream_parser_free(hy41_stream_parser *p);

bool hy41_stream_parser_push(hy41_stream_parser *p,
                             uint32_t            token_id,
                             hy41_stream_delta  *delta_opt,
                             char               *error,
                             size_t              error_size);

bool hy41_stream_parser_finish(hy41_stream_parser *p,
                               hy41_stream_delta  *delta_opt,
                               char               *error,
                               size_t              error_size);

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
                                  size_t                error_size);

#ifdef __cplusplus
}
#endif

#endif

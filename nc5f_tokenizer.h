#ifndef NC5F_TOKENIZER_H
#define NC5F_TOKENIZER_H

#include "ergo_tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native C Tekken v15 (tekken-num3) BPE tokenizer, injection-safe NemoChonk
 * chat renderer, and response parser for Mistral 5 Flash
 * (NemoChonk-Flash-422B-A24B-Preview), loaded directly from shard 1 GGUF.
 *
 * Verified invariants:
 *   - Vocab size: 262,144 (IDs 0..999 special/control, token_type=3;
 *     IDs 1000..1255 single bytes 0x00..0xFF; IDs 1256..262143 merged byte
 *     pieces in strict monotonic Tiktoken rank order, rank = id - 1000).
 *   - Pre-tokenizer: ICU regex implementing Mistral tekken-num3 (right-aligned
 *     3-digit number grouping + Unicode letter/mark case splitting).
 *   - ignore_merges = true: whole pre-tokenized byte slice emits directly if
 *     present in vocab [1000..262143], else Tiktoken min-rank BPE merge.
 *   - Special tokens (IDs 0..999) are NEVER matched inside ordinary text;
 *     structural control IDs are emitted directly during chat rendering.
 */

enum {
    NC5F_TOKEN_UNK           = 0u,
    NC5F_TOKEN_BOS           = 1u,   /* <s> */
    NC5F_TOKEN_EOS           = 2u,   /* </s> */
    NC5F_TOKEN_INST          = 3u,   /* [INST] */
    NC5F_TOKEN_INST_END      = 4u,   /* [/INST] */
    NC5F_TOKEN_TOOLS         = 5u,   /* [AVAILABLE_TOOLS] */
    NC5F_TOKEN_TOOLS_END     = 6u,   /* [/AVAILABLE_TOOLS] */
    NC5F_TOKEN_TOOL_RES      = 7u,   /* [TOOL_RESULTS] */
    NC5F_TOKEN_TOOL_RES_END  = 8u,   /* [/TOOL_RESULTS] */
    NC5F_TOKEN_TOOL_CALLS    = 9u,   /* [TOOL_CALLS] */
    NC5F_TOKEN_IMG           = 10u,  /* [IMG] */
    NC5F_TOKEN_PAD           = 11u,  /* <pad> */
    NC5F_TOKEN_IMG_BREAK     = 12u,  /* [IMG_BREAK] */
    NC5F_TOKEN_IMG_END       = 13u,  /* [IMG_END] */
    NC5F_TOKEN_SYS           = 17u,  /* [SYSTEM_PROMPT] */
    NC5F_TOKEN_SYS_END       = 18u,  /* [/SYSTEM_PROMPT] */
    NC5F_TOKEN_ARGS          = 32u,  /* [ARGS] */
    NC5F_TOKEN_CALL_ID       = 33u,  /* [CALL_ID] */
    NC5F_TOKEN_THINK         = 34u,  /* [THINK] */
    NC5F_TOKEN_THINK_END     = 35u,  /* [/THINK] */
    NC5F_TOKEN_SETTINGS      = 36u,  /* [MODEL_SETTINGS] */
    NC5F_TOKEN_SETTINGS_END  = 37u,  /* [/MODEL_SETTINGS] */
    NC5F_TOKEN_SPECIAL_COUNT = 1000u,
    NC5F_TOKEN_BYTE_BASE     = 1000u,
    NC5F_TOKEN_VOCAB_SIZE    = 262144u
};

typedef struct nc5f_tokenizer nc5f_tokenizer;

/* Load tokenizer directly from a model directory (finds shard 1 GGUF) or a
 * specific GGUF file path. */
bool nc5f_tokenizer_create(nc5f_tokenizer **out,
                           const char      *model_dir_or_gguf,
                           char            *error,
                           size_t           error_size);

void nc5f_tokenizer_destroy(nc5f_tokenizer *tok);

uint32_t nc5f_tokenizer_vocab_size(const nc5f_tokenizer *tok);

/* Append token IDs for ordinary UTF-8 text (special tokens are never matched). */
bool nc5f_tokenizer_encode(const nc5f_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size);

/* Raw bytes for one token ID. Special tokens (< 1000) return their spelling
 * and set *is_special = true. */
bool nc5f_tokenizer_piece(const nc5f_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special);

/* Decode a sequence of token IDs into a malloc-allocated NUL-terminated buffer. */
bool nc5f_tokenizer_decode(const nc5f_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size);

typedef struct {
    const char             *tools_json;          /* OpenAI "tools" JSON array, or NULL */
    const char             *reasoning_effort;    /* "low", "high" (default), or "max" */
    const char             *json_schema;         /* optional raw JSON schema string, or NULL */
    /* Optional multimodal image splice table (NULL/0 for text-only conversations). */
    const char             *image_marker_prefix; /* Private per-request marker prefix, or NULL */
    const uint16_t *const  *image_embds;         /* [image_count] BF16 [n_tokens, 5632] arrays */
    const uint32_t         *image_token_counts;  /* [image_count] vision token counts (excl. IMG_END) */
    size_t                  image_count;
    uint32_t               *out_image_start_positions; /* optional [image_count] token start indices */
} nc5f_chat_options;

/*
 * Render an OpenAI chat conversation into Mistral 5 Flash token IDs following
 * shard 1 tokenizer.chat_template exactly, emitting control tokens by ID so
 * untrusted user/tool content can never inject special tokens.
 */
bool nc5f_chat_render(const nc5f_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const nc5f_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size);

/*
 * Multimodal chat renderer: identical to nc5f_chat_render, and when
 * out_embd_overrides_opt != NULL, allocates an array of out->count BF16 row
 * pointers (caller frees the outer pointer array) aligned 1:1 with out->ids:
 * NULL for text/control tokens and &image_embds[k][j * 5632] for vision rows.
 */
bool nc5f_chat_render_mm(const nc5f_tokenizer     *tok,
                         const ergo_chat_message  *messages,
                         size_t                    message_count,
                         const nc5f_chat_options  *options,
                         ergo_token_buffer        *out,
                         const uint16_t         ***out_embd_overrides_opt,
                         char                     *error,
                         size_t                    error_size);

/*
 * Parse generated token IDs produced after [/INST] (or [/TOOL_RESULTS]):
 *   - [THINK] ... [/THINK] -> reasoning
 *   - [TOOL_CALLS] name [ARGS] {...} (repeatable) -> tool_call_jsons[]
 *   - remaining non-special tokens -> content
 *   - stops at </s> (ID 2)
 */
bool nc5f_response_parse(const nc5f_tokenizer *tok,
                         const uint32_t       *ids,
                         size_t                count,
                         ergo_parsed_response *out,
                         char                 *error,
                         size_t                error_size);

#ifdef __cplusplus
}
#endif

#endif

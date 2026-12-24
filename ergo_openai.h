#ifndef ERGO_OPENAI_H
#define ERGO_OPENAI_H

#include "ergo_tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_OPENAI_MODEL_ID          "Amazon-FMR/Ergo"
#define ERGO_OPENAI_MAX_STOP_SEQS     4u

typedef enum {
    ERGO_TOOL_CHOICE_AUTO = 0,
    ERGO_TOOL_CHOICE_NONE = 1
} ergo_tool_choice_mode;

typedef struct {
    char              *model;
    ergo_chat_message *messages;
    size_t             message_count;
    char              *tools_json; /* compact JSON array string, or NULL */
    char             **tool_names; /* declared function names from tools[] */
    size_t             tool_name_count;
    ergo_tool_choice_mode tool_choice; /* AUTO (default) or NONE */
    uint32_t           max_tokens;
    bool               stream;
    bool               enable_thinking;
    float              temperature;
    float              top_p;
    uint32_t           top_k;
    bool               has_seed;
    uint64_t           seed;
    char              *stop_seqs[ERGO_OPENAI_MAX_STOP_SEQS];
    size_t             stop_count;

    /* Owned backing strings for messages/tool_calls (freed on request_free). */
    char             **owned_strings;
    size_t             owned_string_count;
    ergo_chat_tool_call **owned_tc_arrays;
    size_t             owned_tc_array_count;
} ergo_openai_request;

typedef struct {
    const char *completion_id;
    time_t      created;
    const char *model;
    const char *system_fingerprint;
    const char *finish_reason; /* "stop", "length", or "tool_calls" */
    const char *reasoning;
    size_t      reasoning_size;
    const char *content;
    size_t      content_size;
    const char *const *tool_call_jsons; /* raw {"name":...,"arguments":...} */
    size_t      tool_call_count;
    uint32_t    prompt_tokens;
    uint32_t    cached_tokens;
    uint32_t    completion_tokens;
} ergo_openai_completion;

bool ergo_openai_parse_request(const char          *json,
                               size_t               json_size,
                               uint32_t             default_max_tokens,
                               uint32_t             max_tokens_cap,
                               ergo_openai_request *req,
                               char                *error,
                               size_t               error_size);

void ergo_openai_request_free(ergo_openai_request *req);

bool ergo_openai_build_completion_json(const ergo_openai_completion *comp,
                                       char                        **out_json,
                                       size_t                       *out_size,
                                       char                         *error,
                                       size_t                        error_size);

/* Build one SSE `data: {...}\n\n` chunk frame for role/reasoning/content/tool_calls/final. */
bool ergo_openai_build_sse_chunk(const char *completion_id,
                                 time_t      created,
                                 const char *model,
                                 const char *system_fingerprint,
                                 bool        include_role,
                                 const char *reasoning_delta,
                                 size_t      reasoning_len,
                                 const char *content_delta,
                                 size_t      content_len,
                                 const char *finish_reason, /* NULL for mid-stream */
                                 bool        include_usage,
                                 uint32_t    prompt_tokens,
                                 uint32_t    cached_tokens,
                                 uint32_t    completion_tokens,
                                 char      **out_frame,
                                 size_t     *out_size,
                                 char       *error,
                                 size_t      error_size);

bool ergo_openai_build_sse_tool_call_chunk(const char *completion_id,
                                           time_t      created,
                                           const char *model,
                                           const char *system_fingerprint,
                                           size_t      tool_index,
                                           const char *tool_call_json,
                                           char      **out_frame,
                                           size_t     *out_size,
                                           char       *error,
                                           size_t      error_size);

bool ergo_openai_build_error_json(const char *type,
                                  const char *code,
                                  const char *message,
                                  char      **out_json,
                                  size_t     *out_size);

#ifdef __cplusplus
}
#endif

#endif

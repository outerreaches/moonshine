#include "k3_safetensors.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

typedef struct {
    const char *p;
    const char *end;
} k3_json;

static void k3_set_error(char *error, size_t error_size, const char *fmt, ...) {
    if (!error || error_size == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

static void k3_json_ws(k3_json *json) {
    while (json->p < json->end &&
           (*json->p == ' ' || *json->p == '\n' ||
            *json->p == '\r' || *json->p == '\t')) {
        json->p++;
    }
}

static bool k3_json_take(k3_json *json, char expected) {
    k3_json_ws(json);
    if (json->p >= json->end || *json->p != expected) return false;
    json->p++;
    return true;
}

static bool k3_json_string(k3_json *json, char **out) {
    *out = NULL;
    k3_json_ws(json);
    if (json->p >= json->end || *json->p++ != '"') return false;

    const char *start = json->p;
    size_t max_bytes = (size_t)(json->end - start);
    char *value = malloc(max_bytes + 1u);
    if (!value) return false;

    size_t used = 0;
    while (json->p < json->end) {
        unsigned char c = (unsigned char)*json->p++;
        if (c == '"') {
            value[used] = '\0';
            *out = value;
            return true;
        }
        if (c < 0x20) break;
        if (c != '\\') {
            value[used++] = (char)c;
            continue;
        }
        if (json->p >= json->end) break;
        c = (unsigned char)*json->p++;
        switch (c) {
        case '"': case '\\': case '/': value[used++] = (char)c; break;
        case 'b': value[used++] = '\b'; break;
        case 'f': value[used++] = '\f'; break;
        case 'n': value[used++] = '\n'; break;
        case 'r': value[used++] = '\r'; break;
        case 't': value[used++] = '\t'; break;
        /*
         * Tensor names and dtype strings are ASCII. Reject escaped Unicode
         * instead of silently constructing a different lookup key.
         */
        default:
            free(value);
            return false;
        }
    }
    free(value);
    return false;
}

static bool k3_json_u64(k3_json *json, uint64_t *out) {
    k3_json_ws(json);
    if (json->p >= json->end || *json->p < '0' || *json->p > '9') {
        return false;
    }
    uint64_t value = 0;
    do {
        unsigned digit = (unsigned)(*json->p++ - '0');
        if (value > (UINT64_MAX - digit) / 10u) return false;
        value = value * 10u + digit;
    } while (json->p < json->end && *json->p >= '0' && *json->p <= '9');
    *out = value;
    return true;
}

static bool k3_json_skip(k3_json *json, unsigned depth);

static bool k3_json_skip_object(k3_json *json, unsigned depth) {
    if (!k3_json_take(json, '{')) return false;
    k3_json_ws(json);
    if (json->p < json->end && *json->p == '}') {
        json->p++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        if (!k3_json_string(json, &key) || !k3_json_take(json, ':')) {
            free(key);
            return false;
        }
        free(key);
        if (!k3_json_skip(json, depth + 1u)) return false;
        k3_json_ws(json);
        if (json->p < json->end && *json->p == '}') {
            json->p++;
            return true;
        }
        if (!k3_json_take(json, ',')) return false;
    }
}

static bool k3_json_skip_array(k3_json *json, unsigned depth) {
    if (!k3_json_take(json, '[')) return false;
    k3_json_ws(json);
    if (json->p < json->end && *json->p == ']') {
        json->p++;
        return true;
    }
    for (;;) {
        if (!k3_json_skip(json, depth + 1u)) return false;
        k3_json_ws(json);
        if (json->p < json->end && *json->p == ']') {
            json->p++;
            return true;
        }
        if (!k3_json_take(json, ',')) return false;
    }
}

static bool k3_json_skip(k3_json *json, unsigned depth) {
    if (depth > 64u) return false;
    k3_json_ws(json);
    if (json->p >= json->end) return false;
    if (*json->p == '{') return k3_json_skip_object(json, depth);
    if (*json->p == '[') return k3_json_skip_array(json, depth);
    if (*json->p == '"') {
        char *value = NULL;
        bool ok = k3_json_string(json, &value);
        free(value);
        return ok;
    }
    const char *start = json->p;
    while (json->p < json->end &&
           *json->p != ',' && *json->p != '}' && *json->p != ']' &&
           *json->p != ' ' && *json->p != '\n' &&
           *json->p != '\r' && *json->p != '\t') {
        json->p++;
    }
    return json->p != start;
}

static bool k3_json_u64_array(k3_json *json,
                              uint64_t *values,
                              size_t capacity,
                              size_t *count) {
    *count = 0;
    if (!k3_json_take(json, '[')) return false;
    k3_json_ws(json);
    if (json->p < json->end && *json->p == ']') {
        json->p++;
        return true;
    }
    for (;;) {
        uint64_t value = 0;
        if (*count >= capacity || !k3_json_u64(json, &value)) return false;
        values[(*count)++] = value;
        k3_json_ws(json);
        if (json->p < json->end && *json->p == ']') {
            json->p++;
            return true;
        }
        if (!k3_json_take(json, ',')) return false;
    }
}

static bool k3_append_tensor(k3_st_model *model, const k3_st_tensor *tensor) {
    if (model->tensor_count == model->tensor_capacity) {
        size_t capacity = model->tensor_capacity ?
            model->tensor_capacity * 2u : 8192u;
        if (capacity < model->tensor_capacity ||
            capacity > SIZE_MAX / sizeof(*model->tensors)) {
            return false;
        }
        void *next = realloc(model->tensors,
                             capacity * sizeof(*model->tensors));
        if (!next) return false;
        model->tensors = next;
        model->tensor_capacity = capacity;
    }
    model->tensors[model->tensor_count++] = *tensor;
    return true;
}

static k3_st_dtype k3_dtype_parse(const char *dtype) {
    if (strcmp(dtype, "BF16") == 0) return K3_ST_DTYPE_BF16;
    if (strcmp(dtype, "F32") == 0) return K3_ST_DTYPE_F32;
    if (strcmp(dtype, "U8") == 0) return K3_ST_DTYPE_U8;
    if (strcmp(dtype, "F8_E4M3") == 0) return K3_ST_DTYPE_F8_E4M3;
    return K3_ST_DTYPE_UNKNOWN;
}

static uint64_t k3_dtype_bytes(k3_st_dtype dtype) {
    switch (dtype) {
    case K3_ST_DTYPE_BF16: return 2;
    case K3_ST_DTYPE_F32: return 4;
    case K3_ST_DTYPE_U8: return 1;
    case K3_ST_DTYPE_F8_E4M3: return 1;
    default: return 0;
    }
}

static bool k3_tensor_shape_bytes(const k3_st_tensor *tensor,
                                  uint64_t *bytes) {
    uint64_t elements = 1;
    for (uint8_t i = 0; i < tensor->ndim; i++) {
        if (tensor->shape[i] != 0 &&
            elements > UINT64_MAX / tensor->shape[i]) {
            return false;
        }
        elements *= tensor->shape[i];
    }
    uint64_t width = k3_dtype_bytes(tensor->dtype);
    if (width == 0 || elements > UINT64_MAX / width) return false;
    *bytes = elements * width;
    return true;
}

static bool k3_parse_tensor_value(k3_json *json,
                                  k3_st_tensor *tensor,
                                  uint64_t data_offset,
                                  uint64_t file_bytes) {
    bool have_dtype = false;
    bool have_shape = false;
    bool have_offsets = false;
    uint64_t offsets[2] = {0, 0};
    size_t offset_count = 0;

    if (!k3_json_take(json, '{')) return false;
    for (;;) {
        k3_json_ws(json);
        if (json->p < json->end && *json->p == '}') {
            json->p++;
            break;
        }
        char *key = NULL;
        if (!k3_json_string(json, &key) || !k3_json_take(json, ':')) {
            free(key);
            return false;
        }
        bool ok = true;
        if (strcmp(key, "dtype") == 0) {
            char *dtype = NULL;
            ok = k3_json_string(json, &dtype);
            if (ok) {
                tensor->dtype = k3_dtype_parse(dtype);
                have_dtype = tensor->dtype != K3_ST_DTYPE_UNKNOWN;
            }
            free(dtype);
        } else if (strcmp(key, "shape") == 0) {
            size_t ndim = 0;
            ok = k3_json_u64_array(json, tensor->shape,
                                   K3_ST_MAX_DIMS, &ndim);
            if (ok && ndim <= UINT8_MAX) {
                tensor->ndim = (uint8_t)ndim;
                have_shape = true;
            } else {
                ok = false;
            }
        } else if (strcmp(key, "data_offsets") == 0) {
            ok = k3_json_u64_array(json, offsets, 2u, &offset_count);
            have_offsets = ok && offset_count == 2u;
        } else {
            ok = k3_json_skip(json, 0);
        }
        free(key);
        if (!ok) return false;
        k3_json_ws(json);
        if (json->p < json->end && *json->p == '}') {
            json->p++;
            break;
        }
        if (!k3_json_take(json, ',')) return false;
    }

    if (!have_dtype || !have_shape || !have_offsets ||
        offsets[1] < offsets[0] ||
        data_offset > file_bytes ||
        offsets[1] > file_bytes - data_offset) {
        return false;
    }
    tensor->physical_offset = data_offset + offsets[0];
    tensor->byte_length = offsets[1] - offsets[0];

    uint64_t shape_bytes = 0;
    return k3_tensor_shape_bytes(tensor, &shape_bytes) &&
           shape_bytes == tensor->byte_length;
}

static bool k3_parse_header(k3_st_model *model,
                            uint16_t shard,
                            const char *header,
                            uint64_t header_bytes,
                            char *error,
                            size_t error_size) {
    k3_json json = {header, header + header_bytes};
    k3_st_shard *source = &model->shards[shard];
    if (!k3_json_take(&json, '{')) {
        k3_set_error(error, error_size, "%s: header is not a JSON object",
                     source->path);
        return false;
    }
    for (;;) {
        k3_json_ws(&json);
        if (json.p < json.end && *json.p == '}') {
            json.p++;
            break;
        }
        char *name = NULL;
        if (!k3_json_string(&json, &name) || !k3_json_take(&json, ':')) {
            free(name);
            k3_set_error(error, error_size, "%s: malformed tensor key",
                         source->path);
            return false;
        }
        if (strcmp(name, "__metadata__") == 0) {
            free(name);
            if (!k3_json_skip(&json, 0)) {
                k3_set_error(error, error_size, "%s: malformed metadata",
                             source->path);
                return false;
            }
        } else {
            k3_st_tensor tensor;
            memset(&tensor, 0, sizeof(tensor));
            tensor.name = name;
            tensor.shard = shard;
            if (!k3_parse_tensor_value(&json, &tensor, source->data_offset,
                                       source->file_bytes)) {
                k3_set_error(error, error_size,
                             "%s: invalid tensor entry %s",
                             source->path, name);
                free(name);
                return false;
            }
            if (!k3_append_tensor(model, &tensor)) {
                free(name);
                k3_set_error(error, error_size,
                             "out of memory building tensor directory");
                return false;
            }
        }
        k3_json_ws(&json);
        if (json.p < json.end && *json.p == '}') {
            json.p++;
            break;
        }
        if (!k3_json_take(&json, ',')) {
            k3_set_error(error, error_size, "%s: malformed header delimiter",
                         source->path);
            return false;
        }
    }
    k3_json_ws(&json);
    if (json.p != json.end) {
        k3_set_error(error, error_size, "%s: trailing header content",
                     source->path);
        return false;
    }
    return true;
}

static int k3_tensor_compare(const void *left, const void *right) {
    const k3_st_tensor *a = left;
    const k3_st_tensor *b = right;
    return strcmp(a->name, b->name);
}

static bool k3_read_full(int fd, void *buffer, uint64_t bytes,
                         uint64_t offset) {
    uint8_t *out = buffer;
    uint64_t done = 0;
    while (done < bytes) {
        size_t request = bytes - done > (uint64_t)SSIZE_MAX ?
            (size_t)SSIZE_MAX : (size_t)(bytes - done);
        ssize_t got = pread(fd, out + done, request, (off_t)(offset + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        done += (uint64_t)got;
    }
    return true;
}

static uint64_t k3_load_le64(const uint8_t bytes[8]) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; i++) {
        value |= (uint64_t)bytes[i] << (i * 8u);
    }
    return value;
}

static bool k3_st_model_prepare(k3_st_model *model,
                                size_t shard_count,
                                char *error,
                                size_t error_size) {
    memset(model, 0, sizeof(*model));
    model->shards = calloc(shard_count, sizeof(*model->shards));
    if (!model->shards) {
        k3_set_error(error, error_size, "out of memory allocating shards");
        return false;
    }
    model->shard_count = shard_count;
    for (size_t i = 0; i < shard_count; i++) {
        model->shards[i].fd = -1;
        model->shards[i].direct_fd = -1;
        model->shards[i].mirror_direct_fd = -1;
    }
    return true;
}

static bool k3_st_model_open_shard(k3_st_model *model,
                                   size_t index,
                                   const char *source_path,
                                   int source_fd,
                                   char *error,
                                   size_t error_size) {
    if (!model || index >= model->shard_count || !source_path) {
        if (source_fd >= 0) close(source_fd);
        return false;
    }
    char *path = strdup(source_path);
    if (!path) {
        if (source_fd >= 0) close(source_fd);
        k3_set_error(error, error_size, "out of memory allocating path");
        return false;
    }
    k3_st_shard *shard = &model->shards[index];
    shard->path = path;
    shard->fd = source_fd >= 0 ? source_fd : open(
        path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (shard->fd < 0) {
        k3_set_error(error, error_size, "open %s: %s",
                     path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(shard->fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 8) {
        k3_set_error(error, error_size, "stat %s: %s",
                     path, strerror(errno));
        return false;
    }
    shard->file_bytes = (uint64_t)st.st_size;

    uint8_t prefix[8];
    if (!k3_read_full(shard->fd, prefix, sizeof(prefix), 0)) {
        k3_set_error(error, error_size, "read header prefix %s: %s",
                     path, strerror(errno));
        return false;
    }
    uint64_t header_bytes = k3_load_le64(prefix);
    if (header_bytes == 0 || header_bytes > shard->file_bytes - 8u ||
        header_bytes > SIZE_MAX - 1u) {
        k3_set_error(error, error_size,
                     "%s: invalid header length %" PRIu64,
                     path, header_bytes);
        return false;
    }
    shard->data_offset = 8u + header_bytes;
    char *header = malloc((size_t)header_bytes + 1u);
    if (!header) {
        k3_set_error(error, error_size,
                     "out of memory reading %" PRIu64 "-byte header",
                     header_bytes);
        return false;
    }
    if (!k3_read_full(shard->fd, header, header_bytes, 8u)) {
        free(header);
        k3_set_error(error, error_size, "read header %s: %s",
                     path, strerror(errno));
        return false;
    }
    header[header_bytes] = '\0';
    const bool parsed = k3_parse_header(
        model, (uint16_t)index, header, header_bytes, error, error_size);
    free(header);
    if (!parsed) return false;
    if (O_DIRECT != 0) {
        shard->direct_fd = open(
            path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_DIRECT);
        if (shard->direct_fd >= 0) {
            struct stat direct_status;
            if (fstat(shard->direct_fd, &direct_status) != 0 ||
                !S_ISREG(direct_status.st_mode) ||
                direct_status.st_dev != st.st_dev ||
                direct_status.st_ino != st.st_ino ||
                direct_status.st_size != st.st_size) {
                k3_set_error(error, error_size,
                             "direct-I/O identity mismatch: %s", path);
                return false;
            }
        }
    }
    return true;
}

static bool k3_st_model_finish_open(k3_st_model *model,
                                    char *error,
                                    size_t error_size) {
    qsort(model->tensors, model->tensor_count,
          sizeof(*model->tensors), k3_tensor_compare);
    for (size_t i = 1; i < model->tensor_count; i++) {
        if (strcmp(model->tensors[i - 1u].name,
                   model->tensors[i].name) == 0) {
            k3_set_error(error, error_size, "duplicate tensor name: %s",
                         model->tensors[i].name);
            return false;
        }
    }
    return true;
}

static bool k3_st_model_open_numbered(k3_st_model *model,
                                      const char *root,
                                      size_t shard_count,
                                      unsigned total_digits,
                                      char *error,
                                      size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!model || !root || shard_count == 0 || shard_count > UINT16_MAX ||
        (total_digits != 5u && total_digits != 6u)) {
        k3_set_error(error, error_size, "invalid model-open arguments");
        return false;
    }
    if (!k3_st_model_prepare(model, shard_count, error, error_size)) {
        return false;
    }
    for (size_t i = 0; i < shard_count; i++) {
        const size_t path_bytes = strlen(root) + 64u;
        char *path = malloc(path_bytes);
        if (!path) {
            k3_set_error(error, error_size, "out of memory allocating path");
            goto fail;
        }
        if (total_digits == 5u) {
            snprintf(path, path_bytes,
                     "%s/model-%05zu-of-%05zu.safetensors",
                     root, i + 1u, shard_count);
        } else {
            snprintf(path, path_bytes,
                     "%s/model-%05zu-of-%06zu.safetensors",
                     root, i + 1u, shard_count);
        }
        const bool opened = k3_st_model_open_shard(
            model, i, path, -1, error, error_size);
        free(path);
        if (!opened) goto fail;
    }
    if (!k3_st_model_finish_open(model, error, error_size)) goto fail;
    return true;

fail:
    k3_st_model_close(model);
    return false;
}

bool k3_st_model_open(k3_st_model *model,
                      const char *root,
                      size_t shard_count,
                      char *error,
                      size_t error_size) {
    return k3_st_model_open_numbered(
        model, root, shard_count, 6u, error, error_size);
}

bool k3_st_model_open_5digit_total(k3_st_model *model,
                                    const char *root,
                                    size_t shard_count,
                                    char *error,
                                    size_t error_size) {
    return k3_st_model_open_numbered(
        model, root, shard_count, 5u, error, error_size);
}

bool k3_st_model_open_file(k3_st_model *model,
                           const char *path,
                           char *error,
                           size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!model || !path || path[0] == '\0') {
        k3_set_error(error, error_size,
                     "invalid single-file model-open arguments");
        return false;
    }
    if (!k3_st_model_prepare(model, 1u, error, error_size) ||
        !k3_st_model_open_shard(model, 0u, path, -1, error, error_size) ||
        !k3_st_model_finish_open(model, error, error_size)) {
        k3_st_model_close(model);
        return false;
    }
    return true;
}

bool k3_st_model_open_file_fd(k3_st_model *model,
                              const char *path,
                              int fd,
                              char *error,
                              size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!model || !path || path[0] == '\0' || fd < 0) {
        if (fd >= 0) close(fd);
        k3_set_error(error, error_size,
                     "invalid verified single-file model-open arguments");
        return false;
    }
    if (!k3_st_model_prepare(model, 1u, error, error_size)) {
        close(fd);
        k3_st_model_close(model);
        return false;
    }
    if (!k3_st_model_open_shard(
            model, 0u, path, fd, error, error_size) ||
        !k3_st_model_finish_open(model, error, error_size)) {
        k3_st_model_close(model);
        return false;
    }
    return true;
}

bool k3_st_model_open_paths(k3_st_model *model,
                            const char *const *paths,
                            size_t path_count,
                            char *error,
                            size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!model || !paths || path_count == 0 || path_count > UINT16_MAX) {
        k3_set_error(error, error_size, "invalid path-list model-open arguments");
        return false;
    }
    for (size_t i = 0; i < path_count; i++) {
        if (!paths[i] || paths[i][0] == '\0') {
            k3_set_error(error, error_size, "shard path %zu is empty", i);
            return false;
        }
    }
    if (!k3_st_model_prepare(model, path_count, error, error_size)) {
        return false;
    }
    for (size_t i = 0; i < path_count; i++) {
        if (!k3_st_model_open_shard(model, i, paths[i], -1, error, error_size)) {
            k3_st_model_close(model);
            return false;
        }
    }
    if (!k3_st_model_finish_open(model, error, error_size)) {
        k3_st_model_close(model);
        return false;
    }
    return true;
}

void k3_st_model_close(k3_st_model *model) {
    if (!model) return;
    for (size_t i = 0; i < model->tensor_count; i++) {
        free(model->tensors[i].name);
    }
    free(model->tensors);
    for (size_t i = 0; i < model->shard_count; i++) {
        if (model->shards[i].mirror_direct_fd >= 0) {
            close(model->shards[i].mirror_direct_fd);
        }
        if (model->shards[i].direct_fd >= 0) {
            close(model->shards[i].direct_fd);
        }
        if (model->shards[i].fd >= 0) close(model->shards[i].fd);
        free(model->shards[i].path);
    }
    free(model->shards);
    memset(model, 0, sizeof(*model));
}

bool k3_st_model_attach_mirror(k3_st_model *model,
                               const char  *mirror_root,
                               uint32_t     drive0_pct,
                               char        *error,
                               size_t       error_size) {
    if (error && error_size) error[0] = '\0';
    if (!model || !model->shards || model->shard_count == 0u ||
        !mirror_root || mirror_root[0] == '\0') {
        k3_set_error(error, error_size, "invalid SafeTensors mirror arguments");
        return false;
    }
    if (model->has_mirror) {
        k3_set_error(error, error_size, "SafeTensors mirror already attached");
        return false;
    }
    struct stat root_st;
    if (stat(mirror_root, &root_st) != 0 ||
        (!S_ISDIR(root_st.st_mode) && !S_ISREG(root_st.st_mode))) {
        k3_set_error(error, error_size, "stat mirror %s: %s",
                     mirror_root, strerror(errno));
        return false;
    }
    if (S_ISREG(root_st.st_mode) && model->shard_count != 1u) {
        k3_set_error(error, error_size,
                     "SafeTensors mirror file requires single-shard model");
        return false;
    }
    int *opened = calloc(model->shard_count, sizeof(*opened));
    if (!opened) {
        k3_set_error(error, error_size, "out of memory for mirror descriptors");
        return false;
    }
    for (size_t i = 0; i < model->shard_count; i++) opened[i] = -1;

    for (size_t i = 0; i < model->shard_count; i++) {
        const k3_st_shard *shard = &model->shards[i];
        const char *base = strrchr(shard->path, '/');
        base = base ? (base + 1) : shard->path;
        char target[4096];
        if (S_ISREG(root_st.st_mode)) {
            int n = snprintf(target, sizeof(target), "%s", mirror_root);
            if (n < 0 || (size_t)n >= sizeof(target)) {
                k3_set_error(error, error_size, "mirror path too long");
                goto fail;
            }
        } else {
            int n = snprintf(target, sizeof(target), "%s/%s", mirror_root, base);
            if (n < 0 || (size_t)n >= sizeof(target)) {
                k3_set_error(error, error_size, "mirror path too long");
                goto fail;
            }
        }
        int fd = open(target, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) {
            k3_set_error(error, error_size, "open mirror %s: %s",
                         target, strerror(errno));
            goto fail;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            (uint64_t)st.st_size != shard->file_bytes) {
            close(fd);
            k3_set_error(error, error_size,
                         "mirror size mismatch for %s (got %lld, expected %" PRIu64 ")",
                         target, (long long)st.st_size, shard->file_bytes);
            goto fail;
        }
        uint8_t primary_hdr[72];
        uint8_t mirror_hdr[72];
        size_t check_bytes = shard->data_offset < sizeof(primary_hdr)
            ? (size_t)shard->data_offset : sizeof(primary_hdr);
        if (check_bytes < 8u ||
            !k3_read_full(shard->fd, primary_hdr, check_bytes, 0u) ||
            !k3_read_full(fd, mirror_hdr, check_bytes, 0u) ||
            memcmp(primary_hdr, mirror_hdr, check_bytes) != 0) {
            close(fd);
            k3_set_error(error, error_size,
                         "mirror header mismatch for %s", target);
            goto fail;
        }
        int direct_fd = -1;
        if (O_DIRECT != 0) {
            direct_fd = open(
                target, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_DIRECT);
            if (direct_fd >= 0) {
                struct stat dst;
                if (fstat(direct_fd, &dst) != 0 || !S_ISREG(dst.st_mode) ||
                    dst.st_dev != st.st_dev || dst.st_ino != st.st_ino ||
                    dst.st_size != st.st_size) {
                    close(direct_fd);
                    close(fd);
                    k3_set_error(error, error_size,
                                 "mirror direct-I/O identity mismatch: %s", target);
                    goto fail;
                }
            }
        }
        if (direct_fd >= 0) {
            close(fd);
            opened[i] = direct_fd;
        } else {
            opened[i] = fd;
        }
    }
    for (size_t i = 0; i < model->shard_count; i++) {
        model->shards[i].mirror_direct_fd = opened[i];
    }
    free(opened);
    model->has_mirror = true;
    model->mirror_drive0_pct =
        (drive0_pct > 0u && drive0_pct < 100u) ? drive0_pct : 62u;
    return true;

fail:
    for (size_t i = 0; i < model->shard_count; i++) {
        if (opened[i] >= 0) close(opened[i]);
    }
    free(opened);
    return false;
}

bool k3_st_model_has_mirror(const k3_st_model *model) {
    return model ? model->has_mirror : false;
}

uint32_t k3_st_model_mirror_split_pct(const k3_st_model *model) {
    return (model && model->has_mirror) ? model->mirror_drive0_pct : 100u;
}

const k3_st_tensor *k3_st_find(const k3_st_model *model, const char *name) {
    if (!model || !name) return NULL;
    size_t low = 0;
    size_t high = model->tensor_count;
    while (low < high) {
        size_t middle = low + (high - low) / 2u;
        int cmp = strcmp(name, model->tensors[middle].name);
        if (cmp == 0) return &model->tensors[middle];
        if (cmp < 0) high = middle;
        else low = middle + 1u;
    }
    return NULL;
}

static bool k3_st_read_range(const k3_st_model *model,
                             uint16_t shard_index,
                             uint64_t physical_offset,
                             uint64_t byte_length,
                             uint64_t alignment,
                             uint64_t *aligned_start,
                             uint64_t *allocation_bytes,
                             char *error,
                             size_t error_size) {
    if (!model || shard_index >= model->shard_count || byte_length == 0 ||
        alignment < sizeof(void *) ||
        (alignment & (alignment - 1u)) != 0) {
        k3_set_error(error, error_size, "invalid read-span arguments");
        return false;
    }
    const k3_st_shard *shard = &model->shards[shard_index];
    if (physical_offset > shard->file_bytes ||
        byte_length > shard->file_bytes - physical_offset) {
        k3_set_error(error, error_size, "read span exceeds %s", shard->path);
        return false;
    }
    *aligned_start = physical_offset & ~(alignment - 1u);
    uint64_t data_end = physical_offset + byte_length;
    if (data_end > UINT64_MAX - (alignment - 1u)) {
        k3_set_error(error, error_size, "aligned read range overflow");
        return false;
    }
    uint64_t aligned_end =
        (data_end + alignment - 1u) & ~(alignment - 1u);
    if (aligned_end > shard->file_bytes) {
        /*
         * O_DIRECT cannot safely extend past EOF. The buffered fallback reads
         * the exact span while retaining an aligned destination allocation.
         */
        *aligned_start = physical_offset;
        aligned_end = data_end;
    }
    *allocation_bytes = aligned_end - *aligned_start;
    return true;
}

bool k3_st_read_span_into(const k3_st_model *model,
                          uint16_t shard_index,
                          uint64_t physical_offset,
                          uint64_t byte_length,
                          uint64_t alignment,
                          void *allocation,
                          uint64_t allocation_capacity,
                          k3_st_read_view *view,
                          char *error,
                          size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (view) memset(view, 0, sizeof(*view));
    uint64_t aligned_start = 0;
    uint64_t allocation_bytes = 0;
    if (!view || !allocation) {
        if (error && error_size && error[0] == '\0') {
            k3_set_error(error, error_size,
                         "invalid caller-owned read buffer");
        }
        return false;
    }
    if (!k3_st_read_range(model, shard_index, physical_offset, byte_length,
                          alignment, &aligned_start, &allocation_bytes,
                          error, error_size)) {
        return false;
    }
    if ((uintptr_t)allocation % alignment != 0) {
        k3_set_error(error, error_size,
                     "caller-owned read buffer is not %" PRIu64
                     "-byte aligned", alignment);
        return false;
    }
    if (allocation_bytes > allocation_capacity) {
        k3_set_error(error, error_size,
                     "read needs %" PRIu64 " bytes, buffer has %" PRIu64,
                     allocation_bytes, allocation_capacity);
        return false;
    }

    const k3_st_shard *shard = &model->shards[shard_index];
    int fd = shard->fd;
    bool direct = shard->direct_fd >= 0 &&
                  aligned_start % alignment == 0 &&
                  allocation_bytes % alignment == 0;
    if (direct) fd = shard->direct_fd;
    if (!k3_read_full(fd, allocation, allocation_bytes, aligned_start)) {
        int saved_errno = errno;
        if (!direct ||
            !k3_read_full(shard->fd, allocation, allocation_bytes,
                          aligned_start)) {
            k3_set_error(error, error_size, "read %s: %s",
                         shard->path, strerror(saved_errno));
            return false;
        }
        direct = false;
    }
    view->allocation_bytes = allocation_bytes;
    view->physical_offset = aligned_start;
    view->data = (uint8_t *)allocation +
                 (size_t)(physical_offset - aligned_start);
    view->data_bytes = byte_length;
    view->used_direct_io = direct;
    return true;
}

bool k3_st_read_span(const k3_st_model *model,
                     uint16_t shard_index,
                     uint64_t physical_offset,
                     uint64_t byte_length,
                     uint64_t alignment,
                     k3_st_read *read,
                     char *error,
                     size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (read) memset(read, 0, sizeof(*read));
    uint64_t aligned_start = 0;
    uint64_t allocation_bytes = 0;
    if (!read ||
        !k3_st_read_range(model, shard_index, physical_offset, byte_length,
                          alignment, &aligned_start, &allocation_bytes,
                          error, error_size)) {
        return false;
    }
    if (allocation_bytes > SIZE_MAX) {
        k3_set_error(error, error_size, "read span is too large");
        return false;
    }
    void *allocation = NULL;
    int alloc_rc = posix_memalign(&allocation, (size_t)alignment,
                                  (size_t)allocation_bytes);
    if (alloc_rc != 0) {
        k3_set_error(error, error_size, "aligned allocation: %s",
                     strerror(alloc_rc));
        return false;
    }

    k3_st_read_view view;
    if (!k3_st_read_span_into(model, shard_index, physical_offset, byte_length,
                              alignment, allocation, allocation_bytes, &view,
                              error, error_size)) {
        free(allocation);
        return false;
    }
    read->allocation = allocation;
    read->allocation_bytes = view.allocation_bytes;
    read->physical_offset = view.physical_offset;
    read->data = view.data;
    read->data_bytes = view.data_bytes;
    read->used_direct_io = view.used_direct_io;
    return true;
}

void k3_st_read_release(k3_st_read *read) {
    if (!read) return;
    free(read->allocation);
    memset(read, 0, sizeof(*read));
}

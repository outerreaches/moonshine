#include "ergo_manifest.h"

#include "k3_json.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool fail(char *error, size_t size, const char *format, ...)
{
    if (error != NULL && size > 0u) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, size, format, args);
        va_end(args);
    }
    return false;
}

static bool token_is(const k3_json_document *document, int32_t token,
                     k3_json_type type)
{
    return token >= 0 && (size_t)token < document->token_count &&
           document->tokens[token].type == type;
}

static bool shard_name_safe(const char *name)
{
    if (name == NULL || name[0] == '\0' || name[0] == '/' || name[0] == '-') {
        return false;
    }
    if (strchr(name, '/') != NULL || strchr(name, '\\') != NULL) {
        return false;
    }
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return false;
    }
    const size_t length = strlen(name);
    static const char suffix[] = ".safetensors";
    const size_t suffix_len = sizeof suffix - 1u;
    if (length <= suffix_len ||
        strcmp(name + length - suffix_len, suffix) != 0) {
        return false;
    }
    return true;
}

static int compare_strings(const void *left, const void *right)
{
    return strcmp(*(const char *const *)left, *(const char *const *)right);
}

static int compare_entries(const void *left, const void *right)
{
    const ergo_index_entry *a = left;
    const ergo_index_entry *b = right;
    return strcmp(a->name, b->name);
}

static int32_t find_shard(char **names, size_t count, const char *name)
{
    size_t low = 0u;
    size_t high = count;
    while (low < high) {
        const size_t mid = low + (high - low) / 2u;
        const int order = strcmp(names[mid], name);
        if (order == 0) {
            return (int32_t)mid;
        }
        if (order < 0) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    return -1;
}

void ergo_manifest_free(ergo_manifest *manifest)
{
    if (manifest == NULL) {
        return;
    }
    for (size_t i = 0u; i < manifest->shard_count; i++) {
        free(manifest->shard_names[i]);
    }
    free(manifest->shard_names);
    for (size_t i = 0u; i < manifest->entry_count; i++) {
        free(manifest->entries[i].name);
    }
    free(manifest->entries);
    memset(manifest, 0, sizeof *manifest);
}

bool ergo_manifest_parse(ergo_manifest *manifest,
                         const char    *index_json,
                         size_t         index_size,
                         char          *error,
                         size_t         error_size)
{
    if (manifest == NULL || index_json == NULL) {
        return fail(error, error_size, "invalid manifest parse arguments");
    }
    memset(manifest, 0, sizeof *manifest);

    k3_json_document document;
    memset(&document, 0, sizeof document);
    if (!k3_json_parse(&document, index_json, index_size, error, error_size)) {
        return false;
    }

    bool ok = false;
    const int32_t metadata = k3_json_object_get(&document, document.root,
                                                "metadata");
    const int32_t weights = k3_json_object_get(&document, document.root,
                                               "weight_map");
    if (!token_is(&document, document.root, K3_JSON_OBJECT) ||
        !token_is(&document, metadata, K3_JSON_OBJECT) ||
        !token_is(&document, weights, K3_JSON_OBJECT)) {
        fail(error, error_size, "index is missing metadata or weight_map");
        goto done;
    }

    if (!k3_json_u64(&document,
                     k3_json_object_get(&document, metadata, "total_size"),
                     &manifest->total_size)) {
        fail(error, error_size, "index metadata.total_size is not an integer");
        goto done;
    }
    const size_t count = document.tokens[weights].size;
    if (count == 0u) {
        fail(error, error_size, "weight_map is empty");
        goto done;
    }

    manifest->entries = calloc(count, sizeof *manifest->entries);
    manifest->shard_names = calloc(count, sizeof *manifest->shard_names);
    if (manifest->entries == NULL || manifest->shard_names == NULL) {
        fail(error, error_size, "out of memory allocating manifest");
        goto done;
    }

    for (int32_t key = document.tokens[weights].first_child; key >= 0;) {
        const int32_t value = document.tokens[key].next_sibling;
        if (!token_is(&document, key, K3_JSON_STRING) ||
            !token_is(&document, value, K3_JSON_STRING)) {
            fail(error, error_size, "weight_map entry is not a string pair");
            goto done;
        }
        if (manifest->entry_count >= count) {
            fail(error, error_size, "weight_map has more entries than declared");
            goto done;
        }
        char *tensor = NULL;
        char *shard = NULL;
        if (!k3_json_string_dup(&document, key, &tensor, error, error_size)) {
            goto done;
        }
        if (tensor[0] == '\0') {
            fail(error, error_size, "weight_map has an empty tensor name");
            free(tensor);
            goto done;
        }
        if (!k3_json_string_dup(&document, value, &shard, error, error_size)) {
            free(tensor);
            goto done;
        }
        if (!shard_name_safe(shard)) {
            fail(error, error_size, "unsafe shard name for %s", tensor);
            free(tensor);
            free(shard);
            goto done;
        }

        size_t which = manifest->shard_count;
        for (size_t i = 0u; i < manifest->shard_count; i++) {
            if (strcmp(manifest->shard_names[i], shard) == 0) {
                which = i;
                break;
            }
        }
        if (which == manifest->shard_count) {
            manifest->shard_names[manifest->shard_count++] = shard;
        } else {
            free(shard);
        }
        manifest->entries[manifest->entry_count].name = tensor;
        manifest->entries[manifest->entry_count].shard = (uint16_t)which;
        manifest->entry_count++;

        key = document.tokens[value].next_sibling;
    }
    if (manifest->entry_count != count) {
        fail(error, error_size, "weight_map declared %zu entries, walked %zu",
             count, manifest->entry_count);
        goto done;
    }

    {
        char **ordered = calloc(manifest->shard_count, sizeof *ordered);
        uint16_t *remap = calloc(manifest->shard_count, sizeof *remap);
        if (ordered == NULL || remap == NULL) {
            free(ordered);
            free(remap);
            fail(error, error_size, "out of memory ordering shard names");
            goto done;
        }
        memcpy(ordered, manifest->shard_names,
               manifest->shard_count * sizeof *ordered);
        qsort(ordered, manifest->shard_count, sizeof *ordered, compare_strings);
        for (size_t i = 0u; i < manifest->shard_count; i++) {
            const int32_t pos = find_shard(ordered, manifest->shard_count,
                                           manifest->shard_names[i]);
            if (pos < 0) {
                free(ordered);
                free(remap);
                fail(error, error_size, "shard name lost while ordering");
                goto done;
            }
            remap[i] = (uint16_t)pos;
        }
        for (size_t i = 0u; i < manifest->entry_count; i++) {
            manifest->entries[i].shard = remap[manifest->entries[i].shard];
        }
        memcpy(manifest->shard_names, ordered,
               manifest->shard_count * sizeof *ordered);
        free(ordered);
        free(remap);
    }

    qsort(manifest->entries, manifest->entry_count, sizeof *manifest->entries,
          compare_entries);
    for (size_t i = 1u; i < manifest->entry_count; i++) {
        if (strcmp(manifest->entries[i - 1u].name,
                   manifest->entries[i].name) == 0) {
            fail(error, error_size, "duplicate tensor name in index: %s",
                 manifest->entries[i].name);
            goto done;
        }
    }

    if (manifest->shard_count != ERGO_SHARD_COUNT) {
        fail(error, error_size, "index shard count %zu, expected %u",
             manifest->shard_count, ERGO_SHARD_COUNT);
        goto done;
    }
    if (manifest->entry_count != ERGO_INDEX_TENSOR_COUNT) {
        fail(error, error_size, "index tensor count %zu, expected %u",
             manifest->entry_count, ERGO_INDEX_TENSOR_COUNT);
        goto done;
    }
    if (manifest->total_size != ERGO_INDEX_TOTAL_BYTES) {
        fail(error, error_size, "index total_size %llu, expected %llu",
             (unsigned long long)manifest->total_size,
             (unsigned long long)ERGO_INDEX_TOTAL_BYTES);
        goto done;
    }

    ok = true;
done:
    k3_json_document_free(&document);
    if (!ok) {
        ergo_manifest_free(manifest);
    }
    return ok;
}

static bool read_file(const char *path, char **data, size_t *size,
                      char *error, size_t error_size)
{
    *data = NULL;
    *size = 0u;
    FILE *handle = fopen(path, "rb");
    if (handle == NULL) {
        return fail(error, error_size, "cannot open %s", path);
    }
    if (fseek(handle, 0, SEEK_END) != 0) {
        fclose(handle);
        return fail(error, error_size, "cannot seek %s", path);
    }
    const long length = ftell(handle);
    if (length < 0) {
        fclose(handle);
        return fail(error, error_size, "cannot size %s", path);
    }
    rewind(handle);
    char *buffer = malloc((size_t)length + 1u);
    if (buffer == NULL) {
        fclose(handle);
        return fail(error, error_size, "out of memory reading %s", path);
    }
    if (fread(buffer, 1u, (size_t)length, handle) != (size_t)length) {
        free(buffer);
        fclose(handle);
        return fail(error, error_size, "short read of %s", path);
    }
    fclose(handle);
    buffer[length] = '\0';
    *data = buffer;
    *size = (size_t)length;
    return true;
}

bool ergo_manifest_load_file(ergo_manifest *manifest,
                             const char    *index_path,
                             char          *error,
                             size_t         error_size)
{
    if (manifest == NULL || index_path == NULL) {
        return fail(error, error_size, "invalid manifest load arguments");
    }
    char *json = NULL;
    size_t size = 0u;
    bool ok = read_file(index_path, &json, &size, error, error_size) &&
              ergo_manifest_parse(manifest, json, size, error, error_size);
    free(json);
    return ok;
}

bool ergo_manifest_load(ergo_manifest *manifest,
                        const char    *root,
                        char          *error,
                        size_t         error_size)
{
    if (manifest == NULL || root == NULL) {
        return fail(error, error_size, "invalid manifest load arguments");
    }
    const size_t path_bytes = strlen(root) + 64u;
    char *path = malloc(path_bytes);
    if (path == NULL) {
        return fail(error, error_size, "out of memory allocating path");
    }
    snprintf(path, path_bytes, "%s/" ERGO_INDEX_FILE_NAME, root);
    const bool ok = ergo_manifest_load_file(manifest, path, error, error_size);
    free(path);
    return ok;
}

int32_t ergo_manifest_shard_of(const ergo_manifest *manifest,
                               const char          *tensor_name)
{
    if (manifest == NULL || tensor_name == NULL) {
        return -1;
    }
    size_t low = 0u;
    size_t high = manifest->entry_count;
    while (low < high) {
        const size_t mid = low + (high - low) / 2u;
        const int order = strcmp(manifest->entries[mid].name, tensor_name);
        if (order == 0) {
            return (int32_t)manifest->entries[mid].shard;
        }
        if (order < 0) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    return -1;
}

bool ergo_manifest_open_shard_prefix(const ergo_manifest *manifest,
                                     const char          *root,
                                     size_t               prefix_shards,
                                     k3_st_model         *model,
                                     char                *error,
                                     size_t               error_size)
{
    if (manifest == NULL || root == NULL || model == NULL ||
        prefix_shards == 0u || prefix_shards > manifest->shard_count) {
        return fail(error, error_size, "invalid manifest open arguments");
    }
    char **paths = calloc(prefix_shards, sizeof *paths);
    if (paths == NULL) {
        return fail(error, error_size, "out of memory allocating shard paths");
    }
    bool ok = true;
    for (size_t i = 0u; i < prefix_shards && ok; i++) {
        const size_t bytes = strlen(root) + strlen(manifest->shard_names[i]) + 2u;
        paths[i] = malloc(bytes);
        if (paths[i] == NULL) {
            ok = fail(error, error_size, "out of memory allocating shard path");
            break;
        }
        snprintf(paths[i], bytes, "%s/%s", root, manifest->shard_names[i]);
    }
    if (ok) {
        ok = k3_st_model_open_paths(model, (const char *const *)paths,
                                    prefix_shards, error, error_size);
    }
    for (size_t i = 0u; i < prefix_shards; i++) {
        free(paths[i]);
    }
    free(paths);
    return ok;
}

bool ergo_manifest_open_model(const ergo_manifest *manifest,
                              const char          *root,
                              k3_st_model         *model,
                              char                *error,
                              size_t               error_size)
{
    if (manifest == NULL) {
        return fail(error, error_size, "invalid manifest open arguments");
    }
    return ergo_manifest_open_shard_prefix(manifest, root,
                                           manifest->shard_count,
                                           model, error, error_size);
}

bool ergo_manifest_reconcile(const ergo_manifest *manifest,
                             const k3_st_model   *model,
                             char                *error,
                             size_t               error_size)
{
    if (manifest == NULL || model == NULL || model->tensors == NULL) {
        return fail(error, error_size, "invalid reconcile arguments");
    }
    if (model->tensor_count != manifest->entry_count) {
        return fail(error, error_size,
                    "header tensor count %zu, index lists %zu",
                    model->tensor_count, manifest->entry_count);
    }
    uint64_t payload = 0u;
    for (size_t i = 0u; i < model->tensor_count; i++) {
        const k3_st_tensor *tensor = &model->tensors[i];
        const int32_t shard = ergo_manifest_shard_of(manifest, tensor->name);
        if (shard < 0) {
            return fail(error, error_size, "header tensor %s is not indexed",
                        tensor->name);
        }
        if ((uint16_t)shard != tensor->shard) {
            return fail(error, error_size,
                        "%s: index says shard %d, header says %u",
                        tensor->name, shard, (unsigned)tensor->shard);
        }
        if (payload > UINT64_MAX - tensor->byte_length) {
            return fail(error, error_size, "payload byte sum overflows");
        }
        payload += tensor->byte_length;
    }
    if (payload != manifest->total_size) {
        return fail(error, error_size,
                    "payload byte sum %llu, index total_size %llu",
                    (unsigned long long)payload,
                    (unsigned long long)manifest->total_size);
    }
    return true;
}

bool ergo_manifest_reconcile_partial(const ergo_manifest *manifest,
                                     const k3_st_model   *model,
                                     size_t               prefix_shards,
                                     char                *error,
                                     size_t               error_size)
{
    if (manifest == NULL || model == NULL || model->tensors == NULL ||
        prefix_shards == 0u || prefix_shards > manifest->shard_count) {
        return fail(error, error_size, "invalid partial reconcile arguments");
    }
    size_t expected = 0u;
    for (size_t i = 0u; i < manifest->entry_count; i++) {
        if ((size_t)manifest->entries[i].shard < prefix_shards) {
            expected++;
        }
    }
    if (model->tensor_count != expected) {
        return fail(error, error_size,
                    "partial header tensor count %zu, index expects %zu for %zu shards",
                    model->tensor_count, expected, prefix_shards);
    }
    for (size_t i = 0u; i < model->tensor_count; i++) {
        const k3_st_tensor *tensor = &model->tensors[i];
        const int32_t shard = ergo_manifest_shard_of(manifest, tensor->name);
        if (shard < 0) {
            return fail(error, error_size, "header tensor %s is not indexed",
                        tensor->name);
        }
        if ((uint16_t)shard != tensor->shard || (size_t)shard >= prefix_shards) {
            return fail(error, error_size,
                        "%s: index says shard %d, header says %u",
                        tensor->name, shard, (unsigned)tensor->shard);
        }
    }
    return true;
}

bool ergo_resolve_expert_spans(const k3_st_model *model,
                               uint32_t           layer,
                               uint32_t           expert,
                               ergo_expert_spans *spans,
                               char              *error,
                               size_t             error_size)
{
    if (model == NULL || spans == NULL) {
        return fail(error, error_size, "invalid expert span arguments");
    }
    memset(spans, 0, sizeof *spans);

    if (!ergo_layer_is_moe(layer)) {
        return fail(error, error_size, "layer %u has no routed experts", layer);
    }
    if (expert >= ERGO_ROUTED_EXPERTS_PER_LAYER) {
        return fail(error, error_size, "expert %u out of range", expert);
    }

    char name[96];
    snprintf(name, sizeof name, "layers.%u.feed_forward.up_proj", layer);
    const k3_st_tensor *up = k3_st_find(model, name);
    snprintf(name, sizeof name, "layers.%u.feed_forward.up_proj_scale", layer);
    const k3_st_tensor *up_scale = k3_st_find(model, name);
    snprintf(name, sizeof name, "layers.%u.feed_forward.down_proj", layer);
    const k3_st_tensor *down = k3_st_find(model, name);
    snprintf(name, sizeof name, "layers.%u.feed_forward.down_proj_scale", layer);
    const k3_st_tensor *down_scale = k3_st_find(model, name);

    if (up == NULL || up_scale == NULL || down == NULL || down_scale == NULL) {
        return fail(error, error_size, "missing routed expert stack on layer %u",
                    layer);
    }
    if (!ergo_architecture_validate_tensor(up) ||
        !ergo_architecture_validate_tensor(up_scale) ||
        !ergo_architecture_validate_tensor(down) ||
        !ergo_architecture_validate_tensor(down_scale)) {
        return fail(error, error_size, "invalid routed expert stack on layer %u",
                    layer);
    }
    if (up->shard != up_scale->shard || up->shard != down->shard ||
        up->shard != down_scale->shard) {
        return fail(error, error_size,
                    "layer %u routed expert stacks split across shards", layer);
    }

    spans->shard = up->shard;
    spans->up_packed_offset =
        up->physical_offset + (uint64_t)expert * ERGO_EXPERT_UP_PACKED_BYTES;
    spans->up_packed_bytes = ERGO_EXPERT_UP_PACKED_BYTES;
    spans->up_scale_offset =
        up_scale->physical_offset + (uint64_t)expert * ERGO_EXPERT_UP_SCALE_BYTES;
    spans->up_scale_bytes = ERGO_EXPERT_UP_SCALE_BYTES;
    spans->down_packed_offset =
        down->physical_offset + (uint64_t)expert * ERGO_EXPERT_DOWN_PACKED_BYTES;
    spans->down_packed_bytes = ERGO_EXPERT_DOWN_PACKED_BYTES;
    spans->down_scale_offset =
        down_scale->physical_offset + (uint64_t)expert * ERGO_EXPERT_DOWN_SCALE_BYTES;
    spans->down_scale_bytes = ERGO_EXPERT_DOWN_SCALE_BYTES;
    return true;
}

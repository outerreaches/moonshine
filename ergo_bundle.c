#include "ergo_bundle.h"

#include "k3_json.h"
#include "k3_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static bool fail(char *error, size_t size, const char *fmt, ...)
{
    if (error && size > 0u) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return false;
}

static bool valid_sha256_hex(const char *s)
{
    if (!s || strlen(s) != 64u) return false;
    for (size_t i = 0u; i < 64u; i++) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

static bool safe_rel_path(const char *rel)
{
    if (!rel || rel[0] == '\0' || rel[0] == '/') return false;
    if (strstr(rel, "..") != NULL) return false;
    return true;
}

static bool join_path(char *out, size_t cap, const char *a, const char *b)
{
    const int n = snprintf(out, cap, "%s/%s", a, b);
    return n > 0 && (size_t)n < cap;
}

static bool get_str_dup(const k3_json_document *doc,
                        int32_t                 obj,
                        const char             *key,
                        char                  **out,
                        char                   *error,
                        size_t                  error_size)
{
    const int32_t tok = k3_json_object_get(doc, obj, key);
    if (tok < 0 || doc->tokens[tok].type != K3_JSON_STRING) return false;
    return k3_json_string_dup(doc, tok, out, error, error_size);
}

static bool get_u64_field(const k3_json_document *doc,
                          int32_t                 obj,
                          const char             *key,
                          uint64_t               *out)
{
    const int32_t tok = k3_json_object_get(doc, obj, key);
    if (tok < 0 || doc->tokens[tok].type != K3_JSON_NUMBER) return false;
    return k3_json_u64(doc, tok, out);
}

bool ergo_bundle_detect(const char *root,
                        bool       *present,
                        char       *error,
                        size_t      error_size)
{
    if (present) *present = false;
    if (error && error_size) error[0] = '\0';
    if (!root || !present) return fail(error, error_size, "invalid bundle detect args");
    char path[PATH_MAX];
    if (!join_path(path, sizeof path, root, ERGO_BUNDLE_MANIFEST_NAME)) {
        return fail(error, error_size, "bundle path too long");
    }
    struct stat st;
    if (stat(path, &st) == 0) {
        if (!S_ISREG(st.st_mode)) {
            return fail(error, error_size, "%s is not a regular file", path);
        }
        *present = true;
        return true;
    }
    if (errno == ENOENT) {
        *present = false;
        return true;
    }
    return fail(error, error_size, "stat %s: %s", path, strerror(errno));
}

bool ergo_bundle_load(ergo_bundle *bundle,
                      const char  *root,
                      char        *error,
                      size_t       error_size)
{
    if (bundle) memset(bundle, 0, sizeof *bundle);
    if (error && error_size) error[0] = '\0';
    if (!bundle || !root || root[0] == '\0') {
        return fail(error, error_size, "invalid bundle load args");
    }
    char mpath[PATH_MAX];
    if (!join_path(mpath, sizeof mpath, root, ERGO_BUNDLE_MANIFEST_NAME)) {
        return fail(error, error_size, "bundle manifest path overflow");
    }
    FILE *fp = fopen(mpath, "rb");
    if (!fp) {
        return fail(error, error_size, "open %s: %s", mpath, strerror(errno));
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return fail(error, error_size, "seek %s failed", mpath);
    }
    const long sz = ftell(fp);
    if (sz <= 0 || sz > 1024 * 1024) {
        fclose(fp);
        return fail(error, error_size, "invalid bundle manifest size %ld", sz);
    }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf || fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return fail(error, error_size, "read %s failed", mpath);
    }
    fclose(fp);
    buf[sz] = '\0';

    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, buf, (size_t)sz, error, error_size) ||
        doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        free(buf);
        return fail(error, error_size, "bundle manifest is not a valid JSON object");
    }

    char *schema = NULL;
    char *static_rel = NULL;
    char *static_sha = NULL;
    char *mzg2_rel = NULL;
    char *src_sha = NULL;
    uint64_t layers = 0u, epl = 0u, static_tensors = 0u, static_bytes = 0u;

    bool ok = get_str_dup(&doc, doc.root, "schema", &schema, error, error_size) &&
              strcmp(schema, ERGO_BUNDLE_SCHEMA) == 0 &&
              get_str_dup(&doc, doc.root, "static_file", &static_rel, error, error_size) &&
              safe_rel_path(static_rel) &&
              get_str_dup(&doc, doc.root, "static_sha256", &static_sha, error, error_size) &&
              valid_sha256_hex(static_sha) &&
              get_str_dup(&doc, doc.root, "mzg2_dir", &mzg2_rel, error, error_size) &&
              safe_rel_path(mzg2_rel) &&
              get_str_dup(&doc, doc.root, "source_manifest_sha256", &src_sha, error, error_size) &&
              valid_sha256_hex(src_sha) &&
              get_u64_field(&doc, doc.root, "moe_layers", &layers) &&
              get_u64_field(&doc, doc.root, "experts_per_layer", &epl) &&
              get_u64_field(&doc, doc.root, "static_tensor_count", &static_tensors) &&
              get_u64_field(&doc, doc.root, "static_file_bytes", &static_bytes);
    k3_json_document_free(&doc);
    free(buf);

    if (!ok) {
        free(schema); free(static_rel); free(static_sha);
        free(mzg2_rel); free(src_sha);
        return fail(error, error_size, "bundle manifest missing or invalid required fields");
    }
    if (layers != ERGO_MOE_LAYER_COUNT ||
        epl != ERGO_ROUTED_EXPERTS_PER_LAYER ||
        static_tensors != ERGO_BUNDLE_STATIC_TENSORS ||
        static_bytes == 0u) {
        free(schema); free(static_rel); free(static_sha);
        free(mzg2_rel); free(src_sha);
        return fail(error, error_size,
                    "bundle geometry mismatch (layers=%llu epl=%llu static_tensors=%llu)",
                    (unsigned long long)layers,
                    (unsigned long long)epl,
                    (unsigned long long)static_tensors);
    }

    char abs_root[PATH_MAX];
    const char *base = realpath(root, abs_root) ? abs_root : root;
    snprintf(bundle->root, sizeof bundle->root, "%s", base);
    const bool paths_ok =
        join_path(bundle->static_path, sizeof bundle->static_path, base, static_rel) &&
        join_path(bundle->mzg2_path, sizeof bundle->mzg2_path, base, mzg2_rel);
    if (!paths_ok) {
        free(schema); free(static_rel); free(static_sha);
        free(mzg2_rel); free(src_sha);
        return fail(error, error_size, "bundle member path overflow");
    }
    memcpy(bundle->static_sha256, static_sha, 65u);
    memcpy(bundle->source_manifest_sha256, src_sha, 65u);
    bundle->layers = (uint32_t)layers;
    bundle->experts_per_layer = (uint32_t)epl;
    bundle->static_tensor_count = (uint32_t)static_tensors;
    bundle->static_file_bytes = static_bytes;
    free(schema); free(static_rel); free(static_sha);
    free(mzg2_rel); free(src_sha);
    return true;
}

bool ergo_bundle_open_static(const ergo_bundle *bundle,
                             bool               verify_sha256,
                             k3_st_model       *model,
                             char              *error,
                             size_t             error_size)
{
    if (!bundle || !model) {
        return fail(error, error_size, "invalid bundle open args");
    }
    struct stat st;
    if (stat(bundle->static_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        return fail(error, error_size, "missing static pack %s", bundle->static_path);
    }
    if ((uint64_t)st.st_size != bundle->static_file_bytes) {
        return fail(error, error_size,
                    "static pack size mismatch: got %llu expected %llu",
                    (unsigned long long)st.st_size,
                    (unsigned long long)bundle->static_file_bytes);
    }
    if (verify_sha256 &&
        !k3_sha256_file_matches(bundle->static_path, bundle->static_sha256,
                                error, error_size)) {
        return false;
    }
#ifdef __linux__
    if (verify_sha256) {
        /* Evict the 47.5 GiB static file from Linux page cache right after
         * SHA-256 verification so unified-memory GPU allocations never push
         * anonymous host memory into swap under vm.swappiness > 0. */
        int dfd = open(bundle->static_path, O_RDONLY | O_CLOEXEC);
        if (dfd >= 0) {
            (void)posix_fadvise(dfd, 0, 0, POSIX_FADV_DONTNEED);
            close(dfd);
        }
    }
#endif
    if (!k3_st_model_open_file(model, bundle->static_path, error, error_size)) {
        return false;
    }
    if (model->tensor_count != bundle->static_tensor_count) {
        const size_t got = model->tensor_count;
        k3_st_model_close(model);
        return fail(error, error_size,
                    "static pack tensor count mismatch: got %zu expected %u",
                    got, bundle->static_tensor_count);
    }
    for (size_t i = 0u; i < model->tensor_count; i++) {
        if (!ergo_architecture_validate_tensor(&model->tensors[i])) {
            char bad[128];
            snprintf(bad, sizeof bad, "%s",
                     model->tensors[i].name ? model->tensors[i].name : "<null>");
            k3_st_model_close(model);
            return fail(error, error_size,
                        "static pack tensor %s violates Ergo contract", bad);
        }
    }
    return true;
}

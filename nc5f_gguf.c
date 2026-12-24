#include "nc5f_gguf.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/if_alg.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    GGUF_TYPE_UINT8   = 0u,
    GGUF_TYPE_INT8    = 1u,
    GGUF_TYPE_UINT16  = 2u,
    GGUF_TYPE_INT16   = 3u,
    GGUF_TYPE_UINT32  = 4u,
    GGUF_TYPE_INT32   = 5u,
    GGUF_TYPE_FLOAT32 = 6u,
    GGUF_TYPE_BOOL    = 7u,
    GGUF_TYPE_STRING  = 8u,
    GGUF_TYPE_ARRAY   = 9u,
    GGUF_TYPE_UINT64  = 10u,
    GGUF_TYPE_INT64   = 11u,
    GGUF_TYPE_FLOAT64 = 12u,
};

static void set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

static bool pread_full(int fd, void *buf, size_t bytes, uint64_t off)
{
    uint8_t *p = (uint8_t *)buf;
    while (bytes > 0u) {
        ssize_t r = pread(fd, p, bytes, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += (size_t)r;
        off += (uint64_t)r;
        bytes -= (size_t)r;
    }
    return true;
}

typedef struct {
    int      fd;
    uint64_t file_bytes;
    uint64_t pos;
    uint8_t  buf[65536];
    uint64_t buf_start;
    size_t   buf_len;
} buf_reader;

static bool br_read(buf_reader *br, void *dst, size_t n)
{
    if (n > br->file_bytes || br->pos > br->file_bytes - n) return false;
    uint8_t *out = (uint8_t *)dst;
    while (n > 0u) {
        if (br->pos >= br->buf_start && br->pos < br->buf_start + br->buf_len) {
            size_t avail = (size_t)(br->buf_start + br->buf_len - br->pos);
            size_t take = n < avail ? n : avail;
            memcpy(out, br->buf + (br->pos - br->buf_start), take);
            out += take;
            br->pos += take;
            n -= take;
        } else if (n >= sizeof(br->buf)) {
            if (!pread_full(br->fd, out, n, br->pos)) return false;
            br->pos += n;
            return true;
        } else {
            size_t want = sizeof(br->buf);
            if (want > br->file_bytes - br->pos) want = (size_t)(br->file_bytes - br->pos);
            if (!pread_full(br->fd, br->buf, want, br->pos)) return false;
            br->buf_start = br->pos;
            br->buf_len = want;
        }
    }
    return true;
}

static bool br_skip(buf_reader *br, uint64_t n)
{
    if (n > br->file_bytes || br->pos > br->file_bytes - n) return false;
    br->pos += n;
    return true;
}

static bool br_u32(buf_reader *br, uint32_t *out) { return br_read(br, out, 4u); }
static bool br_u64(buf_reader *br, uint64_t *out) { return br_read(br, out, 8u); }

static bool br_skip_string(buf_reader *br)
{
    uint64_t len = 0u;
    if (!br_u64(br, &len)) return false;
    return br_skip(br, len);
}

static bool br_read_string(buf_reader *br, char **out, size_t max_len)
{
    uint64_t len = 0u;
    if (!br_u64(br, &len) || len > max_len) return false;
    char *s = (char *)malloc((size_t)len + 1u);
    if (!s) return false;
    if (len > 0u && !br_read(br, s, (size_t)len)) {
        free(s);
        return false;
    }
    s[len] = '\0';
    *out = s;
    return true;
}

static size_t scalar_size(uint32_t vtype)
{
    switch (vtype) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:    return 1u;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:   return 2u;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32: return 4u;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64: return 8u;
    default:                return 0u;
    }
}

static bool br_skip_value(buf_reader *br, uint32_t vtype, int depth)
{
    if (depth > 8) return false;
    if (vtype == GGUF_TYPE_STRING) return br_skip_string(br);
    if (vtype == GGUF_TYPE_ARRAY) {
        uint32_t elem_type = 0u;
        uint64_t count = 0u;
        if (!br_u32(br, &elem_type) || !br_u64(br, &count)) return false;
        size_t ss = scalar_size(elem_type);
        if (ss > 0u) {
            if (count > UINT64_MAX / ss) return false;
            return br_skip(br, count * ss);
        }
        for (uint64_t i = 0u; i < count; ++i) {
            if (!br_skip_value(br, elem_type, depth + 1)) return false;
        }
        return true;
    }
    size_t ss = scalar_size(vtype);
    if (ss == 0u) return false;
    return br_skip(br, ss);
}

uint64_t nc5f_gguf_tensor_bytes(uint32_t ggml_type, uint32_t n_dims, const uint64_t ne[4])
{
    if (n_dims == 0u || n_dims > 4u || !ne) return 0u;
    uint64_t blck = 1u;
    uint64_t type_bytes = 0u;
    switch (ggml_type) {
    case NC5F_GGML_TYPE_F32:   blck = 1u;   type_bytes = 4u;   break;
    case NC5F_GGML_TYPE_F16:   blck = 1u;   type_bytes = 2u;   break;
    case NC5F_GGML_TYPE_BF16:  blck = 1u;   type_bytes = 2u;   break;
    case NC5F_GGML_TYPE_I64:   blck = 1u;   type_bytes = 8u;   break;
    case NC5F_GGML_TYPE_Q8_0:  blck = 32u;  type_bytes = 34u;  break;
    case NC5F_GGML_TYPE_Q2_K:  blck = 256u; type_bytes = 84u;  break;
    case NC5F_GGML_TYPE_Q4_K:  blck = 256u; type_bytes = 144u; break;
    case NC5F_GGML_TYPE_MXFP4: blck = 32u;  type_bytes = 17u;  break;
    default: return 0u;
    }
    if (ne[0] == 0u || (ne[0] % blck) != 0u) return 0u;
    uint64_t blocks = ne[0] / blck;
    for (uint32_t d = 1u; d < n_dims; ++d) {
        if (ne[d] == 0u || blocks > UINT64_MAX / ne[d]) return 0u;
        blocks *= ne[d];
    }
    if (blocks > UINT64_MAX / type_bytes) return 0u;
    return blocks * type_bytes;
}

const char *nc5f_gguf_type_name(uint32_t ggml_type)
{
    switch (ggml_type) {
    case NC5F_GGML_TYPE_F32:   return "F32";
    case NC5F_GGML_TYPE_F16:   return "F16";
    case NC5F_GGML_TYPE_I64:   return "I64";
    case NC5F_GGML_TYPE_Q8_0:  return "Q8_0";
    case NC5F_GGML_TYPE_Q2_K:  return "Q2_K";
    case NC5F_GGML_TYPE_Q4_K:  return "Q4_K";
    case NC5F_GGML_TYPE_BF16:  return "BF16";
    case NC5F_GGML_TYPE_MXFP4: return "MXFP4";
    default:                   return "UNKNOWN";
    }
}

static int cmp_tensor_name(const void *a, const void *b)
{
    const nc5f_gguf_tensor *ta = (const nc5f_gguf_tensor *)a;
    const nc5f_gguf_tensor *tb = (const nc5f_gguf_tensor *)b;
    return strcmp(ta->name, tb->name);
}

static int cmp_strptr(const void *a, const void *b)
{
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static bool compute_manifest_sha256(const nc5f_gguf_model *model,
                                    char                   out_hex[65],
                                    char                  *error,
                                    size_t                 error_size)
{
    int alg = socket(AF_ALG, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (alg < 0) {
        set_err(error, error_size, "AF_ALG socket failed: %s", strerror(errno));
        return false;
    }
    struct sockaddr_alg sa;
    memset(&sa, 0, sizeof sa);
    sa.salg_family = AF_ALG;
    memcpy(sa.salg_type, "hash", 5u);
    memcpy(sa.salg_name, "sha256", 7u);
    int op = -1;
    bool ok = (bind(alg, (struct sockaddr *)&sa, sizeof sa) == 0);
    if (ok) {
        op = accept4(alg, NULL, NULL, SOCK_CLOEXEC);
        ok = (op >= 0);
    }
    char line[512];
    for (size_t i = 0u; ok && i < model->tensor_count; ++i) {
        const nc5f_gguf_tensor *t = &model->tensors[i];
        int n = snprintf(line, sizeof line, "%s|%u|%u|%llu,%llu,%llu,%llu|%llu\n",
                         t->name, t->ggml_type, t->n_dims,
                         (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                         (unsigned long long)t->ne[2], (unsigned long long)t->ne[3],
                         (unsigned long long)t->byte_length);
        if (n <= 0 || (size_t)n >= sizeof line) { ok = false; break; }
        size_t sent = 0u;
        while (sent < (size_t)n) {
            ssize_t r = send(op, line + sent, (size_t)n - sent, MSG_MORE);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { ok = false; break; }
            sent += (size_t)r;
        }
    }
    uint8_t digest[32];
    if (ok) {
        ssize_t r;
        do { r = send(op, NULL, 0u, 0); } while (r < 0 && errno == EINTR);
        ok = (r == 0);
        size_t got = 0u;
        while (ok && got < 32u) {
            ssize_t rv = recv(op, digest + got, 32u - got, 0);
            if (rv < 0 && errno == EINTR) continue;
            if (rv <= 0) { ok = false; break; }
            got += (size_t)rv;
        }
    }
    if (op >= 0) close(op);
    if (alg >= 0) close(alg);
    if (!ok) {
        set_err(error, error_size, "AF_ALG sha256 manifest digest failed");
        return false;
    }
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < 32u; ++i) {
        out_hex[i * 2u]      = hex[digest[i] >> 4u];
        out_hex[i * 2u + 1u] = hex[digest[i] & 0x0fu];
    }
    out_hex[64] = '\0';
    return true;
}

static bool parse_one_shard(nc5f_gguf_shard   *sh,
                            uint32_t           shard_idx,
                            const char        *path,
                            nc5f_gguf_tensor **out_tensors,
                            size_t            *out_count,
                            size_t            *out_cap,
                            char               source_manifest_out[65],
                            bool              *static_only_out,
                            char              *error,
                            size_t             error_size)
{
    memset(sh, 0, sizeof *sh);
    sh->fd = -1;
    sh->direct_fd = -1;
    sh->alignment = 32u;

    sh->path = strdup(path);
    if (!sh->path) { set_err(error, error_size, "out of memory"); return false; }

    sh->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (sh->fd < 0) {
        set_err(error, error_size, "open(%s) failed: %s", path, strerror(errno));
        return false;
    }
    sh->direct_fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);

    struct stat st;
    if (fstat(sh->fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
        set_err(error, error_size, "invalid GGUF file: %s", path);
        return false;
    }
    sh->file_bytes = (uint64_t)st.st_size;

    buf_reader br;
    memset(&br, 0, sizeof br);
    br.fd = sh->fd;
    br.file_bytes = sh->file_bytes;

    char magic[4];
    uint32_t version = 0u;
    uint64_t n_tensors = 0u;
    uint64_t n_kv = 0u;
    if (!br_read(&br, magic, 4u) || memcmp(magic, "GGUF", 4u) != 0 ||
        !br_u32(&br, &version) || version != 3u ||
        !br_u64(&br, &n_tensors) || !br_u64(&br, &n_kv)) {
        set_err(error, error_size, "bad GGUF v3 header in %s", path);
        return false;
    }
    sh->tensor_count = n_tensors;

    for (uint64_t k = 0u; k < n_kv; ++k) {
        char *key = NULL;
        uint32_t vtype = 0u;
        if (!br_read_string(&br, &key, 65536u) || !br_u32(&br, &vtype)) {
            free(key);
            set_err(error, error_size, "truncated KV header in %s", path);
            return false;
        }
        bool is_align = (strcmp(key, "general.alignment") == 0 && vtype == GGUF_TYPE_UINT32);
        bool is_src_sha = (strcmp(key, "moonshine.source_manifest_sha256") == 0 && vtype == GGUF_TYPE_STRING);
        free(key);
        if (is_align) {
            uint32_t a = 32u;
            if (!br_u32(&br, &a) || a == 0u || (a & (a - 1u)) != 0u) {
                set_err(error, error_size, "invalid general.alignment in %s", path);
                return false;
            }
            sh->alignment = a;
        } else if (is_src_sha) {
            char *sha = NULL;
            if (!br_read_string(&br, &sha, 128u) || strlen(sha) != 64u) {
                free(sha);
                set_err(error, error_size, "invalid moonshine.source_manifest_sha256 in %s", path);
                return false;
            }
            if (source_manifest_out) memcpy(source_manifest_out, sha, 65u);
            if (static_only_out) *static_only_out = true;
            free(sha);
        } else {
            if (!br_skip_value(&br, vtype, 0)) {
                set_err(error, error_size, "failed skipping KV %llu in %s",
                        (unsigned long long)k, path);
                return false;
            }
        }
    }

    size_t start_idx = *out_count;
    if (n_tensors > 1000000u) {
        set_err(error, error_size, "absurd tensor_count in %s", path);
        return false;
    }
    if (*out_count + (size_t)n_tensors > *out_cap) {
        size_t ncap = (*out_cap == 0u) ? 2048u : (*out_cap * 2u);
        while (ncap < *out_count + (size_t)n_tensors) ncap *= 2u;
        nc5f_gguf_tensor *nt = (nc5f_gguf_tensor *)realloc(
            *out_tensors, ncap * sizeof(*nt));
        if (!nt) { set_err(error, error_size, "out of memory"); return false; }
        *out_tensors = nt;
        *out_cap = ncap;
    }

    for (uint64_t i = 0u; i < n_tensors; ++i) {
        nc5f_gguf_tensor t;
        memset(&t, 0, sizeof t);
        t.shard = shard_idx;
        if (!br_read_string(&br, &t.name, 256u) || !br_u32(&br, &t.n_dims) ||
            t.n_dims == 0u || t.n_dims > 4u) {
            free(t.name);
            set_err(error, error_size, "bad tensor descriptor %llu in %s",
                    (unsigned long long)i, path);
            return false;
        }
        for (uint32_t d = 0u; d < t.n_dims; ++d) {
            if (!br_u64(&br, &t.ne[d])) {
                free(t.name);
                set_err(error, error_size, "truncated tensor dims in %s", path);
                return false;
            }
        }
        for (uint32_t d = t.n_dims; d < 4u; ++d) t.ne[d] = 1u;
        uint64_t rel_off = 0u;
        if (!br_u32(&br, &t.ggml_type) || !br_u64(&br, &rel_off)) {
            free(t.name);
            set_err(error, error_size, "truncated tensor type/offset in %s", path);
            return false;
        }
        t.byte_offset = rel_off;
        t.byte_length = nc5f_gguf_tensor_bytes(t.ggml_type, t.n_dims, t.ne);
        if (t.byte_length == 0u) {
            set_err(error, error_size, "unsupported/invalid tensor %s (type=%u) in %s",
                    t.name, t.ggml_type, path);
            free(t.name);
            return false;
        }
        (*out_tensors)[(*out_count)++] = t;
    }

    const uint64_t align = sh->alignment;
    const uint64_t data_off = (br.pos + align - 1u) / align * align;
    if (data_off > sh->file_bytes) {
        set_err(error, error_size, "GGUF data_offset past EOF in %s", path);
        return false;
    }
    sh->data_offset = data_off;

    for (size_t i = start_idx; i < *out_count; ++i) {
        nc5f_gguf_tensor *t = &(*out_tensors)[i];
        if (t->byte_offset > sh->file_bytes - data_off ||
            t->byte_length > sh->file_bytes - (data_off + t->byte_offset)) {
            set_err(error, error_size, "tensor %s exceeds EOF in %s", t->name, path);
            return false;
        }
        t->byte_offset += data_off;
    }
    return true;
}

bool nc5f_gguf_open_files(nc5f_gguf_model *model,
                          const char *const *paths,
                          size_t            path_count,
                          char             *error,
                          size_t            error_size)
{
    if (!model || !paths || path_count == 0u) {
        set_err(error, error_size, "invalid arguments to nc5f_gguf_open_files");
        return false;
    }
    memset(model, 0, sizeof *model);
    model->shards = (nc5f_gguf_shard *)calloc(path_count, sizeof(*model->shards));
    if (!model->shards) {
        set_err(error, error_size, "out of memory");
        return false;
    }
    for (size_t i = 0u; i < path_count; ++i) {
        model->shards[i].fd = -1;
        model->shards[i].direct_fd = -1;
    }
    model->shard_count = path_count;

    size_t cap = 0u;
    char source_manifest[65];
    memset(source_manifest, 0, sizeof source_manifest);
    for (size_t i = 0u; i < path_count; ++i) {
        if (!parse_one_shard(&model->shards[i], (uint32_t)i, paths[i],
                             &model->tensors, &model->tensor_count, &cap,
                             source_manifest, &model->static_only,
                             error, error_size)) {
            nc5f_gguf_close(model);
            return false;
        }
    }
    qsort(model->tensors, model->tensor_count, sizeof(*model->tensors), cmp_tensor_name);
    for (size_t i = 0u; i < model->tensor_count; ++i) {
        if (i > 0u && strcmp(model->tensors[i - 1u].name, model->tensors[i].name) == 0) {
            set_err(error, error_size, "duplicate tensor name across shards: %s",
                    model->tensors[i].name);
            nc5f_gguf_close(model);
            return false;
        }
        model->total_tensor_bytes += model->tensors[i].byte_length;
    }
    if (model->static_only) {
        memcpy(model->manifest_sha256, source_manifest, 65u);
    } else if (!compute_manifest_sha256(model, model->manifest_sha256, error, error_size)) {
        nc5f_gguf_close(model);
        return false;
    }
    return true;
}

static bool has_suffix(const char *s, const char *suf)
{
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

static bool has_prefix(const char *s, const char *pre)
{
    return strncmp(s, pre, strlen(pre)) == 0;
}

bool nc5f_gguf_open_path(nc5f_gguf_model *model,
                         const char      *path,
                         char            *error,
                         size_t           error_size)
{
    if (!model || !path) {
        set_err(error, error_size, "invalid arguments to nc5f_gguf_open_path");
        return false;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        set_err(error, error_size, "stat(%s) failed: %s", path, strerror(errno));
        return false;
    }
    if (S_ISREG(st.st_mode)) {
        const char *one[1] = { path };
        return nc5f_gguf_open_files(model, one, 1u, error, error_size);
    }
    if (!S_ISDIR(st.st_mode)) {
        set_err(error, error_size, "not a file or directory: %s", path);
        return false;
    }
    DIR *dir = opendir(path);
    if (!dir) {
        set_err(error, error_size, "opendir(%s) failed: %s", path, strerror(errno));
        return false;
    }
    char **list = NULL;
    size_t count = 0u, cap = 0u;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        const char *name = de->d_name;
        if (!has_suffix(name, ".gguf")) continue;
        if (has_prefix(name, "mmproj-") || has_prefix(name, "mtp-")) continue;
        size_t full_len = strlen(path) + 1u + strlen(name) + 1u;
        char *full = (char *)malloc(full_len);
        if (!full) { closedir(dir); goto oom; }
        snprintf(full, full_len, "%s/%s", path, name);
        if (count == cap) {
            size_t ncap = cap ? cap * 2u : 16u;
            char **nl = (char **)realloc(list, ncap * sizeof(*nl));
            if (!nl) { free(full); closedir(dir); goto oom; }
            list = nl;
            cap = ncap;
        }
        list[count++] = full;
    }
    closedir(dir);
    if (count == 0u) {
        free(list);
        set_err(error, error_size, "no main .gguf shards found in %s", path);
        return false;
    }
    qsort(list, count, sizeof(*list), cmp_strptr);
    bool ok = nc5f_gguf_open_files(model, (const char *const *)list, count, error, error_size);
    for (size_t i = 0u; i < count; ++i) free(list[i]);
    free(list);
    return ok;

oom:
    for (size_t i = 0u; i < count; ++i) free(list[i]);
    free(list);
    set_err(error, error_size, "out of memory");
    return false;
}

void nc5f_gguf_close(nc5f_gguf_model *model)
{
    if (!model) return;
    for (size_t i = 0u; i < model->shard_count; ++i) {
        free(model->shards[i].path);
        if (model->shards[i].fd >= 0) close(model->shards[i].fd);
        if (model->shards[i].direct_fd >= 0) close(model->shards[i].direct_fd);
    }
    free(model->shards);
    for (size_t i = 0u; i < model->tensor_count; ++i) {
        free(model->tensors[i].name);
    }
    free(model->tensors);
    memset(model, 0, sizeof *model);
}

const nc5f_gguf_tensor *nc5f_gguf_find_tensor(const nc5f_gguf_model *model,
                                              const char            *name)
{
    if (!model || !name || model->tensor_count == 0u) return NULL;
    size_t lo = 0u, hi = model->tensor_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int c = strcmp(model->tensors[mid].name, name);
        if (c == 0) return &model->tensors[mid];
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

bool nc5f_gguf_pread_shard(const nc5f_gguf_model *model,
                           uint32_t               shard,
                           uint64_t               offset,
                           void                  *dst,
                           size_t                 bytes,
                           char                  *error,
                           size_t                 error_size)
{
    if (!model || shard >= model->shard_count || !dst) {
        set_err(error, error_size, "invalid nc5f_gguf_pread_shard arguments");
        return false;
    }
    const nc5f_gguf_shard *sh = &model->shards[shard];
    if (bytes > sh->file_bytes || offset > sh->file_bytes - bytes) {
        set_err(error, error_size, "shard %u pread out of bounds", shard);
        return false;
    }
    if (!pread_full(sh->fd, dst, bytes, offset)) {
        set_err(error, error_size, "pread failed on shard %u (%s): %s",
                shard, sh->path, strerror(errno));
        return false;
    }
    return true;
}

bool nc5f_gguf_read_tensor(const nc5f_gguf_model  *model,
                           const nc5f_gguf_tensor *tensor,
                           void                   *dst,
                           size_t                  dst_bytes,
                           char                   *error,
                           size_t                  error_size)
{
    if (!model || !tensor || !dst || dst_bytes != tensor->byte_length) {
        set_err(error, error_size, "invalid nc5f_gguf_read_tensor size/args");
        return false;
    }
    return nc5f_gguf_pread_shard(model, tensor->shard, tensor->byte_offset,
                                 dst, dst_bytes, error, error_size);
}

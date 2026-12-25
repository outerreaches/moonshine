#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ds41_snapshot.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define DS41_SNAP_RAW_RING_CAP    2048u
#define DS41_SNAP_DSPARK_HIST_CAP 2048u
#define DS41_SNAP_DSPARK_FEAT_DIM (3u * DS41_HIDDEN_SIZE) /* 15360 */
#define DS41_SNAP_VERSION         1u
#define DS41_SNAP_FLAG_COMPACT_KV (1u << 0)
#define DS41_SNAP_FLAG_HAS_DSPARK (1u << 1)
#define DS41_SNAP_IO_CHUNK        (8u * 1024u * 1024u)

static void snap_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

/* ---------------- Portable streaming xxHash64 (dual-seed -> 128-bit integrity) ---------------- */

#define XXH64_P1 UINT64_C(0x9E3779B185EBCA87)
#define XXH64_P2 UINT64_C(0xC2B2AE3D27D4EB4F)
#define XXH64_P3 UINT64_C(0x165667B19E3779F9)
#define XXH64_P4 UINT64_C(0x85EBCA77C2B2AE63)
#define XXH64_P5 UINT64_C(0x27D4EB2F165667C5)

typedef struct {
    uint64_t total_len;
    uint64_t v1;
    uint64_t v2;
    uint64_t v3;
    uint64_t v4;
    uint8_t  mem[32];
    uint32_t memsize;
    uint64_t seed;
} ds41_xxh64_state;

static inline uint64_t rotl64(uint64_t x, int r)
{
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t read_le64(const uint8_t *p)
{
    uint64_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t read_le32(const uint8_t *p)
{
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t xxh64_round(uint64_t acc, uint64_t input)
{
    acc += input * XXH64_P2;
    acc = rotl64(acc, 31);
    acc *= XXH64_P1;
    return acc;
}

static inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val)
{
    val = xxh64_round(0u, val);
    acc ^= val;
    acc = acc * XXH64_P1 + XXH64_P4;
    return acc;
}

static void xxh64_init(ds41_xxh64_state *st, uint64_t seed)
{
    memset(st, 0, sizeof(*st));
    st->seed = seed;
    st->v1 = seed + XXH64_P1 + XXH64_P2;
    st->v2 = seed + XXH64_P2;
    st->v3 = seed + 0u;
    st->v4 = seed - XXH64_P1;
}

static void xxh64_update(ds41_xxh64_state *st, const void *data, size_t len)
{
    if (!data || len == 0u) return;
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *const b_end = p + len;
    st->total_len += (uint64_t)len;

    if (st->memsize + len < 32u) {
        memcpy(st->mem + st->memsize, p, len);
        st->memsize += (uint32_t)len;
        return;
    }
    if (st->memsize > 0u) {
        const size_t fill = 32u - st->memsize;
        memcpy(st->mem + st->memsize, p, fill);
        st->v1 = xxh64_round(st->v1, read_le64(st->mem + 0u));
        st->v2 = xxh64_round(st->v2, read_le64(st->mem + 8u));
        st->v3 = xxh64_round(st->v3, read_le64(st->mem + 16u));
        st->v4 = xxh64_round(st->v4, read_le64(st->mem + 24u));
        p += fill;
        st->memsize = 0u;
    }
    if (p + 32u <= b_end) {
        const uint8_t *const limit = b_end - 32u;
        uint64_t v1 = st->v1, v2 = st->v2, v3 = st->v3, v4 = st->v4;
        do {
            v1 = xxh64_round(v1, read_le64(p + 0u));
            v2 = xxh64_round(v2, read_le64(p + 8u));
            v3 = xxh64_round(v3, read_le64(p + 16u));
            v4 = xxh64_round(v4, read_le64(p + 24u));
            p += 32u;
        } while (p <= limit);
        st->v1 = v1; st->v2 = v2; st->v3 = v3; st->v4 = v4;
    }
    if (p < b_end) {
        st->memsize = (uint32_t)(b_end - p);
        memcpy(st->mem, p, st->memsize);
    }
}

static uint64_t xxh64_digest(const ds41_xxh64_state *st)
{
    uint64_t h64;
    if (st->total_len >= 32u) {
        h64 = rotl64(st->v1, 1) + rotl64(st->v2, 7) + rotl64(st->v3, 12) + rotl64(st->v4, 18);
        h64 = xxh64_merge_round(h64, st->v1);
        h64 = xxh64_merge_round(h64, st->v2);
        h64 = xxh64_merge_round(h64, st->v3);
        h64 = xxh64_merge_round(h64, st->v4);
    } else {
        h64 = st->seed + XXH64_P5;
    }
    h64 += st->total_len;

    const uint8_t *p = st->mem;
    const uint8_t *const b_end = st->mem + st->memsize;
    while (p + 8u <= b_end) {
        const uint64_t k1 = xxh64_round(0u, read_le64(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * XXH64_P1 + XXH64_P4;
        p += 8u;
    }
    if (p + 4u <= b_end) {
        h64 ^= (uint64_t)read_le32(p) * XXH64_P1;
        h64 = rotl64(h64, 23) * XXH64_P2 + XXH64_P3;
        p += 4u;
    }
    while (p < b_end) {
        h64 ^= (uint64_t)(*p) * XXH64_P5;
        h64 = rotl64(h64, 11) * XXH64_P1;
        p++;
    }
    h64 ^= h64 >> 33;
    h64 *= XXH64_P2;
    h64 ^= h64 >> 29;
    h64 *= XXH64_P3;
    h64 ^= h64 >> 32;
    return h64;
}

typedef struct {
    ds41_xxh64_state h0;
    ds41_xxh64_state h1;
} ds41_hash128;

static void hash128_init(ds41_hash128 *h)
{
    xxh64_init(&h->h0, UINT64_C(0x4D34315330303031)); /* "M41S0001" */
    xxh64_init(&h->h1, UINT64_C(0x9E3779B97F4A7C15));
}

static void hash128_update(ds41_hash128 *h, const void *data, size_t len)
{
    xxh64_update(&h->h0, data, len);
    xxh64_update(&h->h1, data, len);
}

/* ---------------- Binary on-disk header (fixed 232 bytes, little-endian) ---------------- */

typedef struct {
    char     magic[4];                       /* "M41S" */
    uint32_t version;                        /* 1 */
    uint32_t flags;                          /* bit 0: compact_kv, bit 1: has_dspark_hist */
    uint32_t seq_pos;
    uint32_t wmma_prefix_valid_to;
    uint32_t yoco_valid_from;
    uint32_t raw_from;
    uint32_t raw_count;
    uint32_t raw_valid_from[DS41_LAYER_COUNT];
    uint32_t dspark_hist_valid_from;
    uint32_t dspark_hist_valid_to;
    uint64_t payload_bytes;
    uint64_t hash_lo;                        /* dual xxHash64 over header[0..offsetof(hash_lo)) + payload */
    uint64_t hash_hi;
} ds41_snapshot_file_header;

static bool compute_expected_payload_bytes(bool      compact_kv,
                                           uint32_t  seq_pos,
                                           uint32_t  raw_count,
                                           uint32_t  dh_cnt,
                                           uint64_t *out_bytes)
{
    if (seq_pos == 0u || seq_pos > DS41_MAX_CONTEXT) return false;
    if (raw_count > DS41_SNAP_RAW_RING_CAP || raw_count > seq_pos) return false;
    if (dh_cnt > DS41_SNAP_DSPARK_HIST_CAP) return false;

    const uint64_t kv_row_b = compact_kv ? (uint64_t)DS41_NVFP4_ROW_BYTES : (uint64_t)DS41_FP16_ROW_BYTES;
    const uint64_t ik_row_b = compact_kv ? (uint64_t)DS41_MXFP4_IK_BYTES : (uint64_t)DS41_FP16_IK_BYTES;

    uint64_t total = (uint64_t)seq_pos * sizeof(uint32_t);
    for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
        const uint64_t n_rows = (k < 3u) ? (uint64_t)(seq_pos >> 1) : (uint64_t)seq_pos;
        total += n_rows * kv_row_b;
        total += n_rows * ik_row_b;
    }
    total += (uint64_t)DS41_LAYER_COUNT * (uint64_t)raw_count * (uint64_t)DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
    total += 2ull * 3ull * (uint64_t)DS41_ATTN_HEAD_DIM * sizeof(float);
    total += (uint64_t)dh_cnt * (uint64_t)DS41_SNAP_DSPARK_FEAT_DIM * sizeof(float);
    *out_bytes = total;
    return true;
}

ds41_session_snapshot *ds41_session_snapshot_alloc(bool     compact_kv,
                                                   uint32_t seq_pos,
                                                   uint32_t raw_from,
                                                   uint32_t raw_count,
                                                   uint32_t dh_from,
                                                   uint32_t dh_to,
                                                   char    *error,
                                                   size_t   error_size)
{
    if (seq_pos == 0u || seq_pos > DS41_MAX_CONTEXT) {
        snap_err(error, error_size, "invalid snapshot seq_pos %u", seq_pos);
        return NULL;
    }
    if (raw_from > seq_pos || raw_count != (seq_pos - raw_from) || raw_count > DS41_SNAP_RAW_RING_CAP) {
        snap_err(error, error_size, "invalid snapshot raw window [%u..+%u) for seq_pos=%u",
                 raw_from, raw_count, seq_pos);
        return NULL;
    }
    if (dh_to < dh_from || (dh_to - dh_from) > DS41_SNAP_DSPARK_HIST_CAP) {
        snap_err(error, error_size, "invalid snapshot dspark history [%u..%u)", dh_from, dh_to);
        return NULL;
    }

    const uint32_t dh_cnt = dh_to - dh_from;
    uint64_t payload_bytes = 0u;
    if (!compute_expected_payload_bytes(compact_kv, seq_pos, raw_count, dh_cnt, &payload_bytes)) {
        snap_err(error, error_size, "snapshot geometry validation failed");
        return NULL;
    }

    ds41_session_snapshot *s = (ds41_session_snapshot *)calloc(1u, sizeof(*s));
    if (!s) {
        snap_err(error, error_size, "OOM allocating ds41_session_snapshot");
        return NULL;
    }

    s->compact_kv = compact_kv;
    s->seq_pos = seq_pos;
    s->raw_from = raw_from;
    s->raw_count = raw_count;
    s->dspark_hist_valid_from = dh_from;
    s->dspark_hist_valid_to = dh_to;

    s->token_history = (uint32_t *)calloc((size_t)seq_pos, sizeof(uint32_t));
    if (!s->token_history) {
        ds41_session_snapshot_destroy(s);
        snap_err(error, error_size, "OOM allocating snapshot token_history");
        return NULL;
    }

    const size_t kv_row_b = compact_kv ? DS41_NVFP4_ROW_BYTES : DS41_FP16_ROW_BYTES;
    const size_t ik_row_b = compact_kv ? DS41_MXFP4_IK_BYTES : DS41_FP16_IK_BYTES;
    for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
        const size_t n_rows = (k < 3u) ? (size_t)(seq_pos >> 1) : (size_t)seq_pos;
        const size_t kv_b = n_rows * kv_row_b;
        const size_t ik_b = n_rows * ik_row_b;
        s->comp_kv_bytes[k] = kv_b;
        s->idx_k_bytes[k] = ik_b;
        if (kv_b > 0u) {
            s->comp_kv[k] = (uint8_t *)malloc(kv_b);
            if (!s->comp_kv[k]) {
                ds41_session_snapshot_destroy(s);
                snap_err(error, error_size, "OOM allocating snapshot comp_kv[%u] (%zu B)", k, kv_b);
                return NULL;
            }
        }
        if (ik_b > 0u) {
            s->idx_k[k] = (uint8_t *)malloc(ik_b);
            if (!s->idx_k[k]) {
                ds41_session_snapshot_destroy(s);
                snap_err(error, error_size, "OOM allocating snapshot idx_k[%u] (%zu B)", k, ik_b);
                return NULL;
            }
        }
    }

    if (raw_count > 0u) {
        s->raw_kv_elems = (size_t)DS41_LAYER_COUNT * (size_t)raw_count * (size_t)DS41_ATTN_HEAD_DIM;
        s->raw_kv_layers = (uint16_t *)malloc(s->raw_kv_elems * sizeof(uint16_t));
        if (!s->raw_kv_layers) {
            ds41_session_snapshot_destroy(s);
            snap_err(error, error_size, "OOM allocating snapshot raw_kv_layers");
            return NULL;
        }
    }

    if (dh_cnt > 0u) {
        s->dspark_hist_elems = (size_t)dh_cnt * (size_t)DS41_SNAP_DSPARK_FEAT_DIM;
        s->dspark_hist = (float *)malloc(s->dspark_hist_elems * sizeof(float));
        if (!s->dspark_hist) {
            ds41_session_snapshot_destroy(s);
            snap_err(error, error_size, "OOM allocating snapshot dspark_hist");
            return NULL;
        }
    }

    s->total_bytes = sizeof(*s) + (size_t)payload_bytes;
    return s;
}

void ds41_session_snapshot_destroy(ds41_session_snapshot *snap)
{
    if (!snap) return;
    free(snap->token_history);
    for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
        free(snap->comp_kv[k]);
        free(snap->idx_k[k]);
    }
    free(snap->raw_kv_layers);
    free(snap->dspark_hist);
    free(snap);
}

size_t ds41_session_snapshot_bytes(const ds41_session_snapshot *snap)
{
    return snap ? snap->total_bytes : 0u;
}

uint32_t ds41_session_snapshot_seq_pos(const ds41_session_snapshot *snap)
{
    return snap ? snap->seq_pos : 0u;
}

bool ds41_session_snapshot_is_compact_kv(const ds41_session_snapshot *snap)
{
    return snap ? snap->compact_kv : false;
}

uint32_t ds41_session_snapshot_wmma_prefix_len(const ds41_session_snapshot *snap)
{
    return snap ? snap->wmma_prefix_valid_to : 0u;
}

uint32_t ds41_session_snapshot_yoco_valid_from(const ds41_session_snapshot *snap)
{
    return snap ? snap->yoco_valid_from : 0u;
}

void ds41_session_snapshot_get_meta(const ds41_session_snapshot *snap, ds41_snapshot_meta *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!snap) return;
    out->compact_kv = snap->compact_kv;
    out->seq_pos = snap->seq_pos;
    out->wmma_prefix_valid_to = snap->wmma_prefix_valid_to;
    out->yoco_valid_from = snap->yoco_valid_from;
    out->raw_from = snap->raw_from;
    out->raw_count = snap->raw_count;
    memcpy(out->raw_valid_from, snap->raw_valid_from, sizeof(out->raw_valid_from));
    out->dspark_hist_valid_from = snap->dspark_hist_valid_from;
    out->dspark_hist_valid_to = snap->dspark_hist_valid_to;
    out->has_dspark_hist = (snap->dspark_hist != NULL && snap->dspark_hist_elems > 0u);
    out->total_bytes = snap->total_bytes;
}

bool ds41_session_snapshot_can_truncate(const ds41_session_snapshot *snap, uint32_t new_seq_pos)
{
    if (!snap) return false;
    ds41_snapshot_meta m;
    ds41_session_snapshot_get_meta(snap, &m);
    return ds41_snapshot_meta_can_truncate(&m, new_seq_pos);
}

bool ds41_session_snapshot_has_dspark_history(const ds41_session_snapshot *snap,
                                              uint32_t                     pos0,
                                              uint32_t                     count)
{
    if (!snap) return false;
    ds41_snapshot_meta m;
    ds41_session_snapshot_get_meta(snap, &m);
    return ds41_snapshot_meta_has_dspark_history(&m, pos0, count);
}

/* ---------------- Disk spill / reload with atomic rename + 128-bit xxHash64 ---------------- */

static bool write_all_and_hash(int fd, const void *buf, size_t len, ds41_hash128 *h,
                               char *error, size_t error_size)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        const size_t chunk = (len - off > DS41_SNAP_IO_CHUNK) ? DS41_SNAP_IO_CHUNK : (len - off);
        const ssize_t w = write(fd, p + off, chunk);
        if (w < 0) {
            if (errno == EINTR) continue;
            snap_err(error, error_size, "snapshot write failed: %s", strerror(errno));
            return false;
        }
        if (w == 0) {
            snap_err(error, error_size, "snapshot short write (0 bytes)");
            return false;
        }
        if (h) hash128_update(h, p + off, (size_t)w);
        off += (size_t)w;
    }
    return true;
}

static bool pwrite_all(int fd, const void *buf, size_t len, off_t offset,
                       char *error, size_t error_size)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        const ssize_t w = pwrite(fd, p + off, len - off, offset + (off_t)off);
        if (w < 0) {
            if (errno == EINTR) continue;
            snap_err(error, error_size, "snapshot header pwrite failed: %s", strerror(errno));
            return false;
        }
        if (w == 0) {
            snap_err(error, error_size, "snapshot header short pwrite");
            return false;
        }
        off += (size_t)w;
    }
    return true;
}

static bool read_all_and_hash(int fd, void *buf, size_t len, ds41_hash128 *h,
                              char *error, size_t error_size)
{
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        const size_t chunk = (len - off > DS41_SNAP_IO_CHUNK) ? DS41_SNAP_IO_CHUNK : (len - off);
        const ssize_t r = read(fd, p + off, chunk);
        if (r < 0) {
            if (errno == EINTR) continue;
            snap_err(error, error_size, "snapshot read failed: %s", strerror(errno));
            return false;
        }
        if (r == 0) {
            snap_err(error, error_size, "snapshot unexpected EOF (%zu/%zu bytes)", off, len);
            return false;
        }
        if (h) hash128_update(h, p + off, (size_t)r);
        off += (size_t)r;
    }
    return true;
}

bool ds41_session_snapshot_save_file(const ds41_session_snapshot *snap,
                                     const char                  *path,
                                     char                        *error,
                                     size_t                       error_size)
{
    if (!snap || !path || !path[0]) {
        snap_err(error, error_size, "invalid save_file arguments");
        return false;
    }
    const uint32_t dh_cnt = (snap->dspark_hist != NULL && snap->dspark_hist_valid_to > snap->dspark_hist_valid_from)
        ? (snap->dspark_hist_valid_to - snap->dspark_hist_valid_from) : 0u;
    uint64_t payload_bytes = 0u;
    if (!compute_expected_payload_bytes(snap->compact_kv, snap->seq_pos, snap->raw_count, dh_cnt, &payload_bytes)) {
        snap_err(error, error_size, "snapshot state inconsistent for serialization");
        return false;
    }

    static unsigned long long s_tmp_seq = 0ull;
    const unsigned long long seq = __atomic_add_fetch(&s_tmp_seq, 1ull, __ATOMIC_RELAXED);
    const size_t tmp_len = strlen(path) + 64u;
    char *tmp_path = (char *)malloc(tmp_len);
    if (!tmp_path) {
        snap_err(error, error_size, "OOM allocating snapshot temp path");
        return false;
    }
    snprintf(tmp_path, tmp_len, "%s.tmp.%ld.%llu",
             path, (long)getpid(), seq);

    const int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        snap_err(error, error_size, "open temp snapshot %s failed: %s", tmp_path, strerror(errno));
        free(tmp_path);
        return false;
    }

    ds41_snapshot_file_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "M41S", 4u);
    hdr.version = DS41_SNAP_VERSION;
    hdr.flags = (snap->compact_kv ? DS41_SNAP_FLAG_COMPACT_KV : 0u) |
                ((dh_cnt > 0u) ? DS41_SNAP_FLAG_HAS_DSPARK : 0u);
    hdr.seq_pos = snap->seq_pos;
    hdr.wmma_prefix_valid_to = snap->wmma_prefix_valid_to;
    hdr.yoco_valid_from = snap->yoco_valid_from;
    hdr.raw_from = snap->raw_from;
    hdr.raw_count = snap->raw_count;
    memcpy(hdr.raw_valid_from, snap->raw_valid_from, sizeof(hdr.raw_valid_from));
    hdr.dspark_hist_valid_from = (dh_cnt > 0u) ? snap->dspark_hist_valid_from : 0u;
    hdr.dspark_hist_valid_to = (dh_cnt > 0u) ? snap->dspark_hist_valid_to : 0u;
    hdr.payload_bytes = payload_bytes;

    ds41_hash128 h;
    hash128_init(&h);
    const size_t hdr_hashed_len = offsetof(ds41_snapshot_file_header, hash_lo);
    hash128_update(&h, &hdr, hdr_hashed_len);

    bool ok = write_all_and_hash(fd, &hdr, sizeof(hdr), NULL, error, error_size);
    if (ok) {
        ok = write_all_and_hash(fd, snap->token_history, (size_t)snap->seq_pos * sizeof(uint32_t),
                                &h, error, error_size);
    }
    for (uint32_t k = 0u; ok && k < DS41_KV_SOURCE_COUNT; ++k) {
        if (snap->comp_kv_bytes[k] > 0u) {
            ok = write_all_and_hash(fd, snap->comp_kv[k], snap->comp_kv_bytes[k], &h, error, error_size);
        }
        if (ok && snap->idx_k_bytes[k] > 0u) {
            ok = write_all_and_hash(fd, snap->idx_k[k], snap->idx_k_bytes[k], &h, error, error_size);
        }
    }
    if (ok && snap->raw_kv_elems > 0u) {
        ok = write_all_and_hash(fd, snap->raw_kv_layers, snap->raw_kv_elems * sizeof(uint16_t),
                                &h, error, error_size);
    }
    if (ok) {
        ok = write_all_and_hash(fd, snap->carry_kv, sizeof(snap->carry_kv), &h, error, error_size);
    }
    if (ok) {
        ok = write_all_and_hash(fd, snap->carry_score, sizeof(snap->carry_score), &h, error, error_size);
    }
    if (ok && dh_cnt > 0u) {
        ok = write_all_and_hash(fd, snap->dspark_hist, snap->dspark_hist_elems * sizeof(float),
                                &h, error, error_size);
    }
    if (ok) {
        hdr.hash_lo = xxh64_digest(&h.h0);
        hdr.hash_hi = xxh64_digest(&h.h1);
        ok = pwrite_all(fd, &hdr, sizeof(hdr), 0, error, error_size);
    }
    if (ok) {
        /* Flush to NVMe and immediately evict clean pages from Linux page cache so MemAvail
         * stays flat during multi-slot 512K-1M parking on unified-memory APUs. */
        if (fdatasync(fd) != 0) {
            snap_err(error, error_size, "snapshot fdatasync failed: %s", strerror(errno));
            ok = false;
        } else {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
    if (close(fd) != 0 && ok) {
        snap_err(error, error_size, "snapshot close failed: %s", strerror(errno));
        ok = false;
    }
    if (ok && rename(tmp_path, path) != 0) {
        snap_err(error, error_size, "snapshot rename %s -> %s failed: %s",
                 tmp_path, path, strerror(errno));
        ok = false;
    }
    if (!ok) {
        (void)unlink(tmp_path);
    }
    free(tmp_path);
    return ok;
}

bool ds41_session_snapshot_load_file(const char             *path,
                                     ds41_session_snapshot **out,
                                     char                   *error,
                                     size_t                  error_size)
{
    if (!path || !path[0] || !out) {
        snap_err(error, error_size, "invalid load_file arguments");
        return false;
    }
    *out = NULL;

    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        snap_err(error, error_size, "open snapshot %s failed: %s", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(ds41_snapshot_file_header)) {
        snap_err(error, error_size, "snapshot %s invalid or truncated header", path);
        close(fd);
        return false;
    }
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    ds41_snapshot_file_header hdr;
    if (!read_all_and_hash(fd, &hdr, sizeof(hdr), NULL, error, error_size)) {
        close(fd);
        return false;
    }
    if (memcmp(hdr.magic, "M41S", 4u) != 0) {
        snap_err(error, error_size, "snapshot %s bad magic", path);
        close(fd);
        return false;
    }
    if (hdr.version != DS41_SNAP_VERSION) {
        snap_err(error, error_size, "snapshot %s unsupported version %u", path, hdr.version);
        close(fd);
        return false;
    }
    const bool compact_kv = (hdr.flags & DS41_SNAP_FLAG_COMPACT_KV) != 0u;
    const bool has_dspark = (hdr.flags & DS41_SNAP_FLAG_HAS_DSPARK) != 0u;
    if (hdr.dspark_hist_valid_to < hdr.dspark_hist_valid_from) {
        snap_err(error, error_size, "snapshot %s invalid dspark history bounds", path);
        close(fd);
        return false;
    }
    const uint32_t dh_cnt = has_dspark ? (hdr.dspark_hist_valid_to - hdr.dspark_hist_valid_from) : 0u;
    if (has_dspark && dh_cnt == 0u) {
        snap_err(error, error_size, "snapshot %s inconsistent dspark flag", path);
        close(fd);
        return false;
    }
    uint64_t expected_payload = 0u;
    if (!compute_expected_payload_bytes(compact_kv, hdr.seq_pos, hdr.raw_count, dh_cnt, &expected_payload)) {
        snap_err(error, error_size, "snapshot %s invalid geometry", path);
        close(fd);
        return false;
    }
    if (hdr.payload_bytes != expected_payload ||
        (uint64_t)st.st_size != (uint64_t)sizeof(hdr) + expected_payload) {
        snap_err(error, error_size, "snapshot %s size mismatch (file=%llu expected=%llu)",
                 path, (unsigned long long)st.st_size,
                 (unsigned long long)((uint64_t)sizeof(hdr) + expected_payload));
        close(fd);
        return false;
    }

    ds41_session_snapshot *s = ds41_session_snapshot_alloc(
        compact_kv, hdr.seq_pos, hdr.raw_from, hdr.raw_count,
        has_dspark ? hdr.dspark_hist_valid_from : 0u,
        has_dspark ? hdr.dspark_hist_valid_to : 0u,
        error, error_size);
    if (!s) {
        close(fd);
        return false;
    }
    s->wmma_prefix_valid_to = hdr.wmma_prefix_valid_to;
    s->yoco_valid_from = hdr.yoco_valid_from;
    memcpy(s->raw_valid_from, hdr.raw_valid_from, sizeof(s->raw_valid_from));

    ds41_hash128 h;
    hash128_init(&h);
    const size_t hdr_hashed_len = offsetof(ds41_snapshot_file_header, hash_lo);
    hash128_update(&h, &hdr, hdr_hashed_len);

    bool ok = read_all_and_hash(fd, s->token_history, (size_t)s->seq_pos * sizeof(uint32_t),
                                &h, error, error_size);
    for (uint32_t k = 0u; ok && k < DS41_KV_SOURCE_COUNT; ++k) {
        if (s->comp_kv_bytes[k] > 0u) {
            ok = read_all_and_hash(fd, s->comp_kv[k], s->comp_kv_bytes[k], &h, error, error_size);
        }
        if (ok && s->idx_k_bytes[k] > 0u) {
            ok = read_all_and_hash(fd, s->idx_k[k], s->idx_k_bytes[k], &h, error, error_size);
        }
    }
    if (ok && s->raw_kv_elems > 0u) {
        ok = read_all_and_hash(fd, s->raw_kv_layers, s->raw_kv_elems * sizeof(uint16_t),
                               &h, error, error_size);
    }
    if (ok) {
        ok = read_all_and_hash(fd, s->carry_kv, sizeof(s->carry_kv), &h, error, error_size);
    }
    if (ok) {
        ok = read_all_and_hash(fd, s->carry_score, sizeof(s->carry_score), &h, error, error_size);
    }
    if (ok && dh_cnt > 0u) {
        ok = read_all_and_hash(fd, s->dspark_hist, s->dspark_hist_elems * sizeof(float),
                               &h, error, error_size);
    }

    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);

    if (!ok) {
        ds41_session_snapshot_destroy(s);
        return false;
    }

    const uint64_t calc_lo = xxh64_digest(&h.h0);
    const uint64_t calc_hi = xxh64_digest(&h.h1);
    if (calc_lo != hdr.hash_lo || calc_hi != hdr.hash_hi) {
        ds41_session_snapshot_destroy(s);
        snap_err(error, error_size, "snapshot %s checksum mismatch (corrupted file)", path);
        return false;
    }

    *out = s;
    return true;
}

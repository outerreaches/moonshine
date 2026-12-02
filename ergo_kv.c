#include "ergo_kv.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <fcntl.h>
#endif

static void drop_page_cache(FILE *f)
{
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (f != NULL) {
        (void)fflush(f);
        const int fd = fileno(f);
        if (fd >= 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
#else
    (void)f;
#endif
}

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

/* Table-driven CRC64-ECMA-182 (normal poly 0x42F0E1EBA9EA3693). */
static uint64_t crc64_table[256];
static bool crc64_initialized = false;

static void crc64_init(void)
{
    if (crc64_initialized) {
        return;
    }
    const uint64_t poly = UINT64_C(0x42F0E1EBA9EA3693);
    for (uint32_t i = 0u; i < 256u; i++) {
        uint64_t c = (uint64_t)i << 56u;
        for (int b = 0; b < 8; b++) {
            c = (c & (UINT64_C(1) << 63u)) ? ((c << 1u) ^ poly) : (c << 1u);
        }
        crc64_table[i] = c;
    }
    crc64_initialized = true;
}

uint64_t ergo_crc64_ecma(uint64_t crc, const void *data, size_t len)
{
    crc64_init();
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < len; i++) {
        const uint8_t idx = (uint8_t)((crc >> 56u) ^ p[i]);
        crc = (crc << 8u) ^ crc64_table[idx];
    }
    return crc;
}

bool ergo_kv_create(ergo_kv_cache **out,
                    uint64_t        max_context,
                    bool            pre_touch,
                    char           *error,
                    size_t          error_size)
{
    if (out != NULL) {
        *out = NULL;
    }
    if (out == NULL || max_context == 0u ||
        max_context > ERGO_MAX_POSITION_EMBEDDINGS) {
        return fail(error, error_size, "invalid KV max_context %llu",
                    (unsigned long long)max_context);
    }

    ergo_kv_cache *kv = calloc(1u, sizeof *kv);
    if (kv == NULL) {
        return fail(error, error_size, "out of memory allocating KV cache");
    }
    kv->max_context = max_context;
    kv->token_elems = ERGO_KV_TOKEN_ELEMS;
    kv->owns_buffers = true;

    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        const uint64_t cap = ergo_layer_is_global(l) ? max_context
                                                     : (uint64_t)ERGO_LOCAL_WINDOW;
        kv->capacity[l] = (uint32_t)cap;
        const size_t bytes = (size_t)cap * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t);
        kv->k[l] = calloc(1u, bytes);
        kv->v[l] = calloc(1u, bytes);
        if (kv->k[l] == NULL || kv->v[l] == NULL) {
            ergo_kv_destroy(kv);
            return fail(error, error_size,
                        "out of memory allocating KV buffers for layer %u", l);
        }
        if (pre_touch) {
            /* Touch one byte per 4 KiB page to materialize memory up front. */
            uint8_t *pk = (uint8_t *)kv->k[l];
            uint8_t *pv = (uint8_t *)kv->v[l];
            for (size_t off = 0u; off < bytes; off += 4096u) {
                pk[off] = 0u;
                pv[off] = 0u;
            }
        }
    }

    *out = kv;
    return true;
}

bool ergo_kv_create_external_strided(ergo_kv_cache **out,
                                     uint64_t        max_context,
                                     uint32_t        token_elems,
                                     uint16_t       *k_ptrs[ERGO_LAYER_COUNT],
                                     uint16_t       *v_ptrs[ERGO_LAYER_COUNT],
                                     char           *error,
                                     size_t          error_size)
{
    if (out != NULL) {
        *out = NULL;
    }
    if (out == NULL || k_ptrs == NULL || v_ptrs == NULL ||
        token_elems == 0u || token_elems > ERGO_KV_TOKEN_ELEMS ||
        max_context == 0u || max_context > ERGO_MAX_POSITION_EMBEDDINGS) {
        return fail(error, error_size, "invalid external KV arguments");
    }
    ergo_kv_cache *kv = calloc(1u, sizeof *kv);
    if (kv == NULL) {
        return fail(error, error_size, "out of memory allocating KV cache");
    }
    kv->max_context = max_context;
    kv->token_elems = token_elems;
    kv->owns_buffers = false;
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        if (k_ptrs[l] == NULL || v_ptrs[l] == NULL) {
            ergo_kv_destroy(kv);
            return fail(error, error_size, "NULL external KV buffer at layer %u", l);
        }
        kv->capacity[l] = (uint32_t)(ergo_layer_is_global(l)
                                         ? max_context
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        kv->k[l] = k_ptrs[l];
        kv->v[l] = v_ptrs[l];
    }
    *out = kv;
    return true;
}

bool ergo_kv_create_external(ergo_kv_cache **out,
                             uint64_t        max_context,
                             uint16_t       *k_ptrs[ERGO_LAYER_COUNT],
                             uint16_t       *v_ptrs[ERGO_LAYER_COUNT],
                             char           *error,
                             size_t          error_size)
{
    return ergo_kv_create_external_strided(out, max_context, ERGO_KV_TOKEN_ELEMS,
                                           k_ptrs, v_ptrs, error, error_size);
}

void ergo_kv_destroy(ergo_kv_cache *kv)
{
    if (kv == NULL) {
        return;
    }
    if (kv->owns_buffers) {
        for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
            free(kv->k[l]);
            free(kv->v[l]);
        }
    }
    free(kv->tx_saved_swa_k);
    free(kv->tx_saved_swa_v);
    free(kv);
}

void ergo_kv_reset(ergo_kv_cache *kv)
{
    if (kv == NULL) {
        return;
    }
    kv->committed_len = 0u;
    kv->tx_active = false;
    kv->tx_saved_len = 0u;
    kv->tx_chunk_len = 0u;
}

bool ergo_kv_tx_begin(ergo_kv_cache *kv,
                      uint64_t       append_tokens,
                      char          *error,
                      size_t         error_size)
{
    if (kv == NULL || append_tokens == 0u) {
        return fail(error, error_size, "invalid KV transaction arguments");
    }
    if (kv->tx_active) {
        return fail(error, error_size, "KV transaction already active");
    }
    if (kv->committed_len > kv->max_context ||
        append_tokens > kv->max_context - kv->committed_len) {
        return fail(error, error_size,
                    "KV append (%llu + %llu) exceeds max_context %llu",
                    (unsigned long long)kv->committed_len,
                    (unsigned long long)append_tokens,
                    (unsigned long long)kv->max_context);
    }

    /* Snapshot the SWA ring slots that could be overwritten during this tx. */
    const size_t te = (size_t)kv->token_elems;
    const size_t save_tokens = (size_t)(append_tokens < ERGO_LOCAL_WINDOW
                                            ? append_tokens
                                            : ERGO_LOCAL_WINDOW);
    if (save_tokens > kv->tx_saved_swa_cap_tokens) {
        const size_t total_elems = 48u * save_tokens * te;
        uint16_t *nk = realloc(kv->tx_saved_swa_k, total_elems * sizeof *nk);
        uint16_t *nv = realloc(kv->tx_saved_swa_v, total_elems * sizeof *nv);
        if (nk == NULL || nv == NULL) {
            if (nk != NULL) kv->tx_saved_swa_k = nk;
            if (nv != NULL) kv->tx_saved_swa_v = nv;
            return fail(error, error_size, "out of memory growing KV rollback journal");
        }
        kv->tx_saved_swa_k = nk;
        kv->tx_saved_swa_v = nv;
        kv->tx_saved_swa_cap_tokens = save_tokens;
    }

    size_t swa_idx = 0u;
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        if (ergo_layer_is_global(l)) {
            continue;
        }
        uint16_t *dst_k = kv->tx_saved_swa_k + swa_idx * save_tokens * te;
        uint16_t *dst_v = kv->tx_saved_swa_v + swa_idx * save_tokens * te;
        for (size_t t = 0u; t < save_tokens; t++) {
            const uint64_t pos = kv->committed_len + (uint64_t)t;
            memcpy(dst_k + t * te, ergo_kv_k_ptr(kv, l, pos), te * sizeof(uint16_t));
            memcpy(dst_v + t * te, ergo_kv_v_ptr(kv, l, pos), te * sizeof(uint16_t));
        }
        swa_idx++;
    }

    kv->tx_active = true;
    kv->tx_saved_len = kv->committed_len;
    kv->tx_chunk_len = append_tokens;
    return true;
}

bool ergo_kv_tx_write(ergo_kv_cache  *kv,
                      uint32_t        layer,
                      uint64_t        pos,
                      const uint16_t *k_token,
                      const uint16_t *v_token)
{
    if (kv == NULL || !kv->tx_active || layer >= ERGO_LAYER_COUNT ||
        k_token == NULL || v_token == NULL) {
        return false;
    }
    if (pos < kv->tx_saved_len || pos >= kv->tx_saved_len + kv->tx_chunk_len) {
        return false;
    }
    memcpy(ergo_kv_k_ptr(kv, layer, pos), k_token, (size_t)kv->token_elems * sizeof(uint16_t));
    memcpy(ergo_kv_v_ptr(kv, layer, pos), v_token, (size_t)kv->token_elems * sizeof(uint16_t));
    return true;
}

bool ergo_kv_tx_commit(ergo_kv_cache *kv)
{
    if (kv == NULL || !kv->tx_active) {
        return false;
    }
    kv->committed_len = kv->tx_saved_len + kv->tx_chunk_len;
    kv->tx_active = false;
    kv->tx_chunk_len = 0u;
    return true;
}

bool ergo_kv_tx_commit_partial(ergo_kv_cache *kv, uint64_t keep_tokens)
{
    if (kv == NULL || !kv->tx_active || keep_tokens > kv->tx_chunk_len) {
        return false;
    }
    if (keep_tokens == kv->tx_chunk_len) {
        return ergo_kv_tx_commit(kv);
    }
    if (keep_tokens == 0u) {
        ergo_kv_tx_rollback(kv);
        return true;
    }
    /* Restore the rejected tail [keep_tokens .. tx_chunk_len - 1] in SWA ring buffers.
     * Note: exact when tx_chunk_len <= ERGO_LOCAL_WINDOW (true for all speculative steps). */
    if (kv->tx_chunk_len > (uint64_t)ERGO_LOCAL_WINDOW) {
        return false;
    }
    const size_t te = (size_t)kv->token_elems;
    const size_t save_tokens = (size_t)kv->tx_chunk_len;
    size_t swa_idx = 0u;
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        if (ergo_layer_is_global(l)) {
            continue;
        }
        const uint16_t *src_k = kv->tx_saved_swa_k + swa_idx * save_tokens * te;
        const uint16_t *src_v = kv->tx_saved_swa_v + swa_idx * save_tokens * te;
        for (size_t t = (size_t)keep_tokens; t < save_tokens; t++) {
            const uint64_t pos = kv->tx_saved_len + (uint64_t)t;
            memcpy(ergo_kv_k_ptr(kv, l, pos), src_k + t * te, te * sizeof(uint16_t));
            memcpy(ergo_kv_v_ptr(kv, l, pos), src_v + t * te, te * sizeof(uint16_t));
        }
        swa_idx++;
    }
    kv->committed_len = kv->tx_saved_len + keep_tokens;
    kv->tx_active = false;
    kv->tx_chunk_len = 0u;
    return true;
}

void ergo_kv_tx_rollback(ergo_kv_cache *kv)
{
    if (kv == NULL || !kv->tx_active) {
        return;
    }
    const size_t te = (size_t)kv->token_elems;
    const size_t save_tokens = (size_t)(kv->tx_chunk_len < ERGO_LOCAL_WINDOW
                                            ? kv->tx_chunk_len
                                            : ERGO_LOCAL_WINDOW);
    size_t swa_idx = 0u;
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        if (ergo_layer_is_global(l)) {
            continue;
        }
        const uint16_t *src_k = kv->tx_saved_swa_k + swa_idx * save_tokens * te;
        const uint16_t *src_v = kv->tx_saved_swa_v + swa_idx * save_tokens * te;
        for (size_t t = 0u; t < save_tokens; t++) {
            const uint64_t pos = kv->tx_saved_len + (uint64_t)t;
            memcpy(ergo_kv_k_ptr(kv, l, pos), src_k + t * te, te * sizeof(uint16_t));
            memcpy(ergo_kv_v_ptr(kv, l, pos), src_v + t * te, te * sizeof(uint16_t));
        }
        swa_idx++;
    }
    kv->committed_len = kv->tx_saved_len;
    kv->tx_active = false;
    kv->tx_chunk_len = 0u;
}

bool ergo_kv_can_truncate(const ergo_kv_cache *kv, uint64_t target_len)
{
    if (kv == NULL || kv->tx_active || target_len > kv->committed_len) {
        return false;
    }
    if (target_len == 0u || target_len == kv->committed_len) {
        return true;
    }
    /* Global layers retain all positions 0..committed_len-1.
     * SWA-512 layers retain the last 512 written positions:
     *   [max(0, committed_len - 512), committed_len).
     * Target requires [max(0, target_len - 512), target_len).
     * That window is intact iff max(0, committed_len - 512) <= max(0, target_len - 512),
     * i.e. committed_len <= 512! (Or target_len == committed_len handled above.) */
    return kv->committed_len <= (uint64_t)ERGO_LOCAL_WINDOW;
}

bool ergo_kv_truncate(ergo_kv_cache *kv, uint64_t target_len)
{
    if (!ergo_kv_can_truncate(kv, target_len)) {
        return false;
    }
    kv->committed_len = target_len;
    return true;
}

uint64_t ergo_kv_fingerprint(const ergo_kv_cache *kv)
{
    if (kv == NULL) {
        return 0u;
    }
    uint64_t crc = 0u;
    crc = ergo_crc64_ecma(crc, &kv->committed_len, sizeof kv->committed_len);
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        const uint64_t live = ergo_layer_is_global(l)
                                  ? kv->committed_len
                                  : (kv->committed_len < ERGO_LOCAL_WINDOW
                                         ? kv->committed_len
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        const uint64_t first = kv->committed_len - live;
        for (uint64_t p = first; p < kv->committed_len; p++) {
            crc = ergo_crc64_ecma(crc, ergo_kv_k_ptr(kv, l, p),
                                  (size_t)kv->token_elems * sizeof(uint16_t));
            crc = ergo_crc64_ecma(crc, ergo_kv_v_ptr(kv, l, p),
                                  (size_t)kv->token_elems * sizeof(uint16_t));
        }
    }
    return crc;
}

/* ---- Versioned double-CRC64 binary checkpoint ---- */

#pragma pack(push, 1)
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t reserved;
    uint64_t layout_crc64;
    uint64_t committed_len;
    uint64_t payload_bytes;
    uint64_t payload_crc64;
    uint64_t header_crc64;
    uint8_t  padding[72];
} ergo_kv_ckpt_header;
#pragma pack(pop)

static uint64_t expected_payload_bytes(uint64_t committed_len)
{
    const uint64_t swa_live = committed_len < ERGO_LOCAL_WINDOW
                                  ? committed_len
                                  : (uint64_t)ERGO_LOCAL_WINDOW;
    const uint64_t total_token_layers = 48u * swa_live + 16u * committed_len;
    return total_token_layers * (uint64_t)ERGO_KV_TOKEN_BYTES;
}

static uint64_t compute_header_crc(const ergo_kv_ckpt_header *h)
{
    /* Hash all fields up to header_crc64 (first 48 bytes). */
    return ergo_crc64_ecma(0u, h, offsetof(ergo_kv_ckpt_header, header_crc64));
}

bool ergo_kv_export_file(const ergo_kv_cache *kv,
                         const char          *path,
                         char                *error,
                         size_t               error_size)
{
    if (kv == NULL || path == NULL || kv->tx_active ||
        kv->token_elems != ERGO_KV_TOKEN_ELEMS) {
        return fail(error, error_size, "invalid KV export arguments");
    }
    ergo_kv_ckpt_header hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, "ERGOKV1\0", 8u);
    hdr.version = ERGO_KV_CHECKPOINT_VERSION;
    hdr.layout_crc64 = ERGO_KV_LAYOUT_CRC64;
    hdr.committed_len = kv->committed_len;
    hdr.payload_bytes = expected_payload_bytes(kv->committed_len);

    uint64_t payload_crc = 0u;
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        const uint64_t live = ergo_layer_is_global(l)
                                  ? kv->committed_len
                                  : (kv->committed_len < ERGO_LOCAL_WINDOW
                                         ? kv->committed_len
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        const uint64_t first = kv->committed_len - live;
        for (uint64_t p = first; p < kv->committed_len; p++) {
            payload_crc = ergo_crc64_ecma(payload_crc, ergo_kv_k_ptr(kv, l, p),
                                          ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
            payload_crc = ergo_crc64_ecma(payload_crc, ergo_kv_v_ptr(kv, l, p),
                                          ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        }
    }
    hdr.payload_crc64 = payload_crc;
    hdr.header_crc64 = compute_header_crc(&hdr);

    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return fail(error, error_size, "cannot open %s for writing", path);
    }
    bool ok = fwrite(&hdr, 1u, sizeof hdr, f) == sizeof hdr;
    for (uint32_t l = 0u; ok && l < ERGO_LAYER_COUNT; l++) {
        const uint64_t live = ergo_layer_is_global(l)
                                  ? kv->committed_len
                                  : (kv->committed_len < ERGO_LOCAL_WINDOW
                                         ? kv->committed_len
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        const uint64_t first = kv->committed_len - live;
        const size_t kv_half = ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t);
        for (uint64_t p = first; ok && p < kv->committed_len; p++) {
            if (fwrite(ergo_kv_k_ptr(kv, l, p), 1u, kv_half, f) != kv_half ||
                fwrite(ergo_kv_v_ptr(kv, l, p), 1u, kv_half, f) != kv_half) {
                ok = false;
            }
        }
    }
    if (fclose(f) != 0) {
        ok = false;
    }
    if (!ok) {
        return fail(error, error_size, "write failed for %s", path);
    }
    return true;
}

bool ergo_kv_import_file(ergo_kv_cache *kv,
                         const char    *path,
                         char          *error,
                         size_t         error_size)
{
    if (kv == NULL || path == NULL || kv->tx_active ||
        kv->token_elems != ERGO_KV_TOKEN_ELEMS) {
        return fail(error, error_size, "invalid KV import arguments");
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return fail(error, error_size, "cannot open %s", path);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return fail(error, error_size, "cannot seek %s", path);
    }
    const long file_len = ftell(f);
    if (file_len < (long)sizeof(ergo_kv_ckpt_header)) {
        fclose(f);
        return fail(error, error_size, "checkpoint %s is truncated", path);
    }
    rewind(f);

    ergo_kv_ckpt_header hdr;
    if (fread(&hdr, 1u, sizeof hdr, f) != sizeof hdr) {
        fclose(f);
        return fail(error, error_size, "cannot read checkpoint header %s", path);
    }
    if (memcmp(hdr.magic, "ERGOKV1\0", 8u) != 0 ||
        hdr.version != ERGO_KV_CHECKPOINT_VERSION ||
        hdr.reserved != 0u ||
        hdr.header_crc64 != compute_header_crc(&hdr)) {
        fclose(f);
        return fail(error, error_size, "checkpoint header CRC or magic invalid");
    }
    if (hdr.layout_crc64 != ERGO_KV_LAYOUT_CRC64) {
        fclose(f);
        return fail(error, error_size, "checkpoint layout_crc64 mismatch");
    }
    if (hdr.committed_len > kv->max_context) {
        fclose(f);
        return fail(error, error_size,
                    "checkpoint length %llu exceeds max_context %llu",
                    (unsigned long long)hdr.committed_len,
                    (unsigned long long)kv->max_context);
    }
    if (hdr.payload_bytes != expected_payload_bytes(hdr.committed_len) ||
        (uint64_t)file_len != sizeof hdr + hdr.payload_bytes) {
        fclose(f);
        return fail(error, error_size, "checkpoint payload size mismatch");
    }

    /* Pre-mutation pass: verify payload CRC64 before touching live KV state! */
    uint8_t *scratch = malloc(65536u);
    if (scratch == NULL) {
        fclose(f);
        return fail(error, error_size, "out of memory verifying checkpoint");
    }
    uint64_t rem = hdr.payload_bytes;
    uint64_t check_crc = 0u;
    while (rem > 0u) {
        const size_t chunk = rem < 65536u ? (size_t)rem : 65536u;
        if (fread(scratch, 1u, chunk, f) != chunk) {
            free(scratch);
            fclose(f);
            return fail(error, error_size, "short read verifying checkpoint");
        }
        check_crc = ergo_crc64_ecma(check_crc, scratch, chunk);
        rem -= chunk;
    }
    free(scratch);
    if (check_crc != hdr.payload_crc64) {
        fclose(f);
        return fail(error, error_size, "checkpoint payload CRC64 mismatch");
    }

    /* Verification succeeded; now rewind past header and populate live KV. */
    if (fseek(f, (long)sizeof hdr, SEEK_SET) != 0) {
        fclose(f);
        return fail(error, error_size, "cannot rewind checkpoint %s", path);
    }
    const size_t kv_half = ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t);
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        const uint64_t live = ergo_layer_is_global(l)
                                  ? hdr.committed_len
                                  : (hdr.committed_len < ERGO_LOCAL_WINDOW
                                         ? hdr.committed_len
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        const uint64_t first = hdr.committed_len - live;
        for (uint64_t p = first; p < hdr.committed_len; p++) {
            if (fread(ergo_kv_k_ptr(kv, l, p), 1u, kv_half, f) != kv_half ||
                fread(ergo_kv_v_ptr(kv, l, p), 1u, kv_half, f) != kv_half) {
                fclose(f);
                return fail(error, error_size, "short read loading checkpoint");
            }
        }
    }
    drop_page_cache(f);
    fclose(f);
    kv->committed_len = hdr.committed_len;
    return true;
}

bool ergo_kv_export_file_tp2(const ergo_kv_cache  *kv,
                             const char           *path,
                             ergo_kv_peer_read_fn  peer_read,
                             void                 *peer_ctx,
                             char                 *error,
                             size_t                error_size)
{
    const uint32_t half_elems = ERGO_KV_TOKEN_ELEMS / 2u;
    if (kv == NULL || path == NULL || kv->tx_active ||
        kv->token_elems != half_elems || peer_read == NULL) {
        return fail(error, error_size, "invalid TP=2 KV export arguments");
    }

    char tmp_path[4200];
    const int ntmp = snprintf(tmp_path, sizeof tmp_path, "%s.tmp", path);
    if (ntmp <= 0 || (size_t)ntmp >= sizeof tmp_path) {
        return fail(error, error_size, "checkpoint path too long");
    }

    FILE *f = fopen(tmp_path, "wb");
    if (f == NULL) {
        return fail(error, error_size, "cannot open %s for writing", tmp_path);
    }

    ergo_kv_ckpt_header hdr;
    memset(&hdr, 0, sizeof hdr);
    if (fwrite(&hdr, 1u, sizeof hdr, f) != sizeof hdr) {
        fclose(f);
        (void)remove(tmp_path);
        return fail(error, error_size, "placeholder header write failed for %s", tmp_path);
    }

    const uint64_t chunk_cap = 256u;
    const size_t half_bytes = (size_t)half_elems * sizeof(uint16_t);
    uint16_t *k_r1 = (uint16_t *)malloc((size_t)chunk_cap * half_bytes);
    uint16_t *v_r1 = (uint16_t *)malloc((size_t)chunk_cap * half_bytes);
    uint8_t  *merged = (uint8_t *)malloc((size_t)chunk_cap * ERGO_KV_TOKEN_BYTES);
    if (!k_r1 || !v_r1 || !merged) {
        free(k_r1);
        free(v_r1);
        free(merged);
        fclose(f);
        (void)remove(tmp_path);
        return fail(error, error_size, "out of memory allocating TP=2 KV export buffers");
    }

    uint64_t payload_crc = 0u;
    bool ok = true;
    for (uint32_t l = 0u; ok && l < ERGO_LAYER_COUNT; l++) {
        const uint64_t live = ergo_layer_is_global(l)
                                  ? kv->committed_len
                                  : (kv->committed_len < ERGO_LOCAL_WINDOW
                                         ? kv->committed_len
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        const uint64_t first = kv->committed_len - live;
        for (uint64_t off = 0u; ok && off < live; off += chunk_cap) {
            const uint64_t n = (live - off < chunk_cap) ? (live - off) : chunk_cap;
            const uint64_t p0 = first + off;
            if (!peer_read(peer_ctx, l, p0, n, k_r1, v_r1, error, error_size)) {
                ok = false;
                break;
            }
            for (uint64_t t = 0u; t < n; t++) {
                uint8_t *dst = merged + (size_t)t * ERGO_KV_TOKEN_BYTES;
                memcpy(dst, ergo_kv_k_ptr(kv, l, p0 + t), half_bytes);
                memcpy(dst + half_bytes, k_r1 + (size_t)t * half_elems, half_bytes);
                memcpy(dst + 2u * half_bytes, ergo_kv_v_ptr(kv, l, p0 + t), half_bytes);
                memcpy(dst + 3u * half_bytes, v_r1 + (size_t)t * half_elems, half_bytes);
            }
            const size_t nbytes = (size_t)n * ERGO_KV_TOKEN_BYTES;
            payload_crc = ergo_crc64_ecma(payload_crc, merged, nbytes);
            if (fwrite(merged, 1u, nbytes, f) != nbytes) {
                fail(error, error_size, "write failed for %s", tmp_path);
                ok = false;
            }
        }
    }

    free(k_r1);
    free(v_r1);
    free(merged);

    if (ok) {
        memcpy(hdr.magic, "ERGOKV1\0", 8u);
        hdr.version = ERGO_KV_CHECKPOINT_VERSION;
        hdr.reserved = 0u;
        hdr.layout_crc64 = ERGO_KV_LAYOUT_CRC64;
        hdr.committed_len = kv->committed_len;
        hdr.payload_bytes = expected_payload_bytes(kv->committed_len);
        hdr.payload_crc64 = payload_crc;
        hdr.header_crc64 = compute_header_crc(&hdr);
        if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&hdr, 1u, sizeof hdr, f) != sizeof hdr) {
            fail(error, error_size, "header finalize failed for %s", tmp_path);
            ok = false;
        }
    }
    drop_page_cache(f);
    if (fclose(f) != 0 && ok) {
        fail(error, error_size, "close failed for %s", tmp_path);
        ok = false;
    }
    if (!ok) {
        (void)remove(tmp_path);
        return false;
    }
    if (rename(tmp_path, path) != 0) {
        (void)remove(tmp_path);
        return fail(error, error_size, "atomic rename %s -> %s failed", tmp_path, path);
    }
    return true;
}

bool ergo_kv_import_file_tp2(ergo_kv_cache        *kv,
                             const char           *path,
                             ergo_kv_peer_ctrl_fn  peer_begin,
                             ergo_kv_peer_write_fn peer_write,
                             ergo_kv_peer_ctrl_fn  peer_finish,
                             void                 *peer_ctx,
                             char                 *error,
                             size_t                error_size)
{
    const uint32_t half_elems = ERGO_KV_TOKEN_ELEMS / 2u;
    if (kv == NULL || path == NULL || kv->tx_active ||
        kv->token_elems != half_elems || peer_write == NULL) {
        return fail(error, error_size, "invalid TP=2 KV import arguments");
    }

    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return fail(error, error_size, "cannot open %s", path);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return fail(error, error_size, "cannot seek %s", path);
    }
    const long file_len = ftell(f);
    if (file_len < (long)sizeof(ergo_kv_ckpt_header)) {
        fclose(f);
        return fail(error, error_size, "checkpoint %s is truncated", path);
    }
    rewind(f);

    ergo_kv_ckpt_header hdr;
    if (fread(&hdr, 1u, sizeof hdr, f) != sizeof hdr) {
        fclose(f);
        return fail(error, error_size, "cannot read checkpoint header %s", path);
    }
    if (memcmp(hdr.magic, "ERGOKV1\0", 8u) != 0 ||
        hdr.version != ERGO_KV_CHECKPOINT_VERSION ||
        hdr.reserved != 0u ||
        hdr.header_crc64 != compute_header_crc(&hdr)) {
        fclose(f);
        return fail(error, error_size, "checkpoint header CRC or magic invalid");
    }
    if (hdr.layout_crc64 != ERGO_KV_LAYOUT_CRC64) {
        fclose(f);
        return fail(error, error_size, "checkpoint layout_crc64 mismatch");
    }
    if (hdr.committed_len > kv->max_context) {
        fclose(f);
        return fail(error, error_size,
                    "checkpoint length %llu exceeds max_context %llu",
                    (unsigned long long)hdr.committed_len,
                    (unsigned long long)kv->max_context);
    }
    if (hdr.payload_bytes != expected_payload_bytes(hdr.committed_len) ||
        (uint64_t)file_len != sizeof hdr + hdr.payload_bytes) {
        fclose(f);
        return fail(error, error_size, "checkpoint payload size mismatch");
    }

    /* Pre-mutation pass: verify payload CRC64 before touching Rank 0 or Rank 1! */
    uint8_t *scratch = (uint8_t *)malloc(65536u);
    if (scratch == NULL) {
        fclose(f);
        return fail(error, error_size, "out of memory verifying checkpoint");
    }
    uint64_t rem = hdr.payload_bytes;
    uint64_t check_crc = 0u;
    while (rem > 0u) {
        const size_t chunk = rem < 65536u ? (size_t)rem : 65536u;
        if (fread(scratch, 1u, chunk, f) != chunk) {
            free(scratch);
            fclose(f);
            return fail(error, error_size, "short read verifying checkpoint");
        }
        check_crc = ergo_crc64_ecma(check_crc, scratch, chunk);
        rem -= chunk;
    }
    free(scratch);
    if (check_crc != hdr.payload_crc64) {
        fclose(f);
        return fail(error, error_size, "checkpoint payload CRC64 mismatch");
    }

    if (fseek(f, (long)sizeof hdr, SEEK_SET) != 0) {
        fclose(f);
        return fail(error, error_size, "cannot rewind checkpoint %s", path);
    }

    if (peer_begin != NULL && !peer_begin(peer_ctx, hdr.committed_len, error, error_size)) {
        drop_page_cache(f);
        fclose(f);
        return false;
    }

    const uint64_t chunk_cap = 256u;
    const size_t half_bytes = (size_t)half_elems * sizeof(uint16_t);
    uint16_t *k_r1 = (uint16_t *)malloc((size_t)chunk_cap * half_bytes);
    uint16_t *v_r1 = (uint16_t *)malloc((size_t)chunk_cap * half_bytes);
    uint8_t  *merged = (uint8_t *)malloc((size_t)chunk_cap * ERGO_KV_TOKEN_BYTES);
    if (!k_r1 || !v_r1 || !merged) {
        free(k_r1);
        free(v_r1);
        free(merged);
        drop_page_cache(f);
        fclose(f);
        return fail(error, error_size, "out of memory allocating TP=2 KV import buffers");
    }

    bool ok = true;
    for (uint32_t l = 0u; ok && l < ERGO_LAYER_COUNT; l++) {
        const uint64_t live = ergo_layer_is_global(l)
                                  ? hdr.committed_len
                                  : (hdr.committed_len < ERGO_LOCAL_WINDOW
                                         ? hdr.committed_len
                                         : (uint64_t)ERGO_LOCAL_WINDOW);
        const uint64_t first = hdr.committed_len - live;
        for (uint64_t off = 0u; ok && off < live; off += chunk_cap) {
            const uint64_t n = (live - off < chunk_cap) ? (live - off) : chunk_cap;
            const uint64_t p0 = first + off;
            const size_t nbytes = (size_t)n * ERGO_KV_TOKEN_BYTES;
            if (fread(merged, 1u, nbytes, f) != nbytes) {
                fail(error, error_size, "short read loading TP=2 checkpoint");
                ok = false;
                break;
            }
            for (uint64_t t = 0u; t < n; t++) {
                const uint8_t *src = merged + (size_t)t * ERGO_KV_TOKEN_BYTES;
                memcpy(ergo_kv_k_ptr(kv, l, p0 + t), src, half_bytes);
                memcpy(k_r1 + (size_t)t * half_elems, src + half_bytes, half_bytes);
                memcpy(ergo_kv_v_ptr(kv, l, p0 + t), src + 2u * half_bytes, half_bytes);
                memcpy(v_r1 + (size_t)t * half_elems, src + 3u * half_bytes, half_bytes);
            }
            if (!peer_write(peer_ctx, l, p0, n, k_r1, v_r1, error, error_size)) {
                ok = false;
                break;
            }
        }
    }

    free(k_r1);
    free(v_r1);
    free(merged);
    drop_page_cache(f);
    fclose(f);

    if (!ok) {
        return false;
    }
    if (peer_finish != NULL && !peer_finish(peer_ctx, hdr.committed_len, error, error_size)) {
        return false;
    }
    kv->committed_len = hdr.committed_len;
    return true;
}

#ifndef K3_SHA256_H
#define K3_SHA256_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

bool k3_sha256_fd_matches(int fd,
                          const char *label,
                          const char *expected_hex,
                          char *error,
                          size_t error_size);

bool k3_sha256_file_matches(const char *path,
                            const char *expected_hex,
                            char *error,
                            size_t error_size);

bool k3_sha256_file_digest(const char *path,
                           uint8_t out_digest[32],
                           char *error,
                           size_t error_size);

/* Pure-C FIPS 180-4 in-memory SHA-256 (zero syscalls, portable across Linux & Darwin). */
typedef struct {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t  block[64];
    size_t   block_len;
} k3_sha256_ctx;

void k3_sha256_init(k3_sha256_ctx *ctx);
void k3_sha256_update(k3_sha256_ctx *ctx, const void *data, size_t len);
void k3_sha256_final(k3_sha256_ctx *ctx, uint8_t out_digest[32]);
void k3_sha256_bytes(const void *data, size_t len, uint8_t out_digest[32]);

#ifdef __cplusplus
}
#endif

#endif

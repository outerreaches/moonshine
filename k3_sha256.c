#include "k3_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/if_alg.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

static void sha_error(char *error, size_t error_size,
                      const char *format, ...) {
    if (!error || error_size == 0u) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static bool send_all_more(int fd, const uint8_t *data, size_t bytes) {
    size_t sent = 0u;
    while (sent < bytes) {
        const ssize_t result = send(fd, data + sent, bytes - sent, MSG_MORE);
        if (result < 0 && errno == EINTR) continue;
        if (result <= 0) return false;
        sent += (size_t)result;
    }
    return true;
}

static bool receive_full(int fd, uint8_t *data, size_t bytes) {
    size_t received = 0u;
    while (received < bytes) {
        const ssize_t result = recv(fd, data + received, bytes - received, 0);
        if (result < 0 && errno == EINTR) continue;
        if (result <= 0) return false;
        received += (size_t)result;
    }
    return true;
}

static bool same_file_version(const struct stat *before,
                              const struct stat *after) {
    return before->st_dev == after->st_dev &&
        before->st_ino == after->st_ino &&
        before->st_size == after->st_size &&
        before->st_mtim.tv_sec == after->st_mtim.tv_sec &&
        before->st_mtim.tv_nsec == after->st_mtim.tv_nsec &&
        before->st_ctim.tv_sec == after->st_ctim.tv_sec &&
        before->st_ctim.tv_nsec == after->st_ctim.tv_nsec;
}

static bool sha256_fd(int file, uint8_t digest[32], int *failure_errno) {
    struct stat before;
    if (fstat(file, &before) != 0) {
        *failure_errno = errno;
        return false;
    }
    if (!S_ISREG(before.st_mode) || before.st_size < 0) {
        *failure_errno = EINVAL;
        return false;
    }
    int algorithm = socket(AF_ALG, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    int operation = -1;
    uint8_t *buffer = NULL;
    bool ok = algorithm >= 0;
    struct sockaddr_alg address;
    memset(&address, 0, sizeof(address));
    address.salg_family = AF_ALG;
    memcpy(address.salg_type, "hash", 5u);
    memcpy(address.salg_name, "sha256", 7u);
    if (ok) ok = bind(algorithm, (struct sockaddr *)&address,
                      sizeof(address)) == 0;
    if (ok) {
        operation = accept4(algorithm, NULL, NULL, SOCK_CLOEXEC);
        ok = operation >= 0;
    }
    if (ok) {
        buffer = (uint8_t *)malloc(1024u * 1024u);
        if (!buffer) errno = ENOMEM;
        ok = buffer != NULL;
    }
    off_t offset = 0;
    while (ok && offset < before.st_size) {
        size_t request = 1024u * 1024u;
        if ((off_t)request > before.st_size - offset) {
            request = (size_t)(before.st_size - offset);
        }
        const ssize_t count = pread(file, buffer, request, offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            if (count == 0) errno = EIO;
            ok = false;
            break;
        }
        ok = send_all_more(operation, buffer, (size_t)count);
        offset += count;
    }
    if (ok) {
        ssize_t result;
        do {
            result = send(operation, NULL, 0u, 0);
        } while (result < 0 && errno == EINTR);
        ok = result == 0 && receive_full(operation, digest, 32u);
    }
    struct stat after;
    if (ok && (fstat(file, &after) != 0 ||
               !same_file_version(&before, &after))) {
        errno = ESTALE;
        ok = false;
    }
    if (!ok) *failure_errno = errno ? errno : EIO;
    free(buffer);
    if (operation >= 0) close(operation);
    if (algorithm >= 0) close(algorithm);
    return ok;
}

static int hex_value(char value) {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    return -1;
}

static bool parse_digest(const char *expected_hex, uint8_t expected[32],
                         char *error, size_t error_size) {
    if (!expected_hex || strlen(expected_hex) != 64u) {
        sha_error(error, error_size, "invalid expected SHA-256");
        return false;
    }
    for (size_t index = 0u; index < 32u; ++index) {
        const int high = hex_value(expected_hex[index * 2u]);
        const int low = hex_value(expected_hex[index * 2u + 1u]);
        if (high < 0 || low < 0) {
            sha_error(error, error_size, "invalid expected SHA-256");
            return false;
        }
        expected[index] = (uint8_t)((high << 4) | low);
    }
    return true;
}

bool k3_sha256_fd_matches(int fd,
                          const char *label,
                          const char *expected_hex,
                          char *error,
                          size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (fd < 0) {
        sha_error(error, error_size, "invalid SHA-256 file descriptor");
        return false;
    }
    uint8_t expected[32];
    if (!parse_digest(expected_hex, expected, error, error_size)) return false;
    uint8_t actual[32];
    int failure_errno = 0;
    if (!sha256_fd(fd, actual, &failure_errno)) {
        sha_error(error, error_size, "SHA-256 failed for %s: %s",
                  label ? label : "file descriptor", strerror(failure_errno));
        return false;
    }
    if (memcmp(actual, expected, sizeof(actual)) != 0) {
        sha_error(error, error_size, "SHA-256 mismatch: %s",
                  label ? label : "file descriptor");
        return false;
    }
    return true;
}

bool k3_sha256_file_matches(const char *path,
                            const char *expected_hex,
                            char *error,
                            size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!path) {
        sha_error(error, error_size, "invalid SHA-256 path");
        return false;
    }
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        sha_error(error, error_size, "open SHA-256 input %s: %s",
                  path, strerror(errno));
        return false;
    }
    const bool ok = k3_sha256_fd_matches(
        fd, path, expected_hex, error, error_size);
    close(fd);
    return ok;
}

bool k3_sha256_file_digest(const char *path,
                           uint8_t out_digest[32],
                           char *error,
                           size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!path || !out_digest) {
        sha_error(error, error_size, "invalid SHA-256 digest arguments");
        return false;
    }
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        sha_error(error, error_size, "open SHA-256 input %s: %s",
                  path, strerror(errno));
        return false;
    }
    int failure_errno = 0;
    const bool ok = sha256_fd(fd, out_digest, &failure_errno);
    close(fd);
    if (!ok) {
        sha_error(error, error_size, "SHA-256 failed for %s: %s",
                  path, strerror(failure_errno));
        return false;
    }
    return true;
}

static inline uint32_t sha_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] <<  8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = sha_rotr32(w[i - 15], 7u) ^ sha_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = sha_rotr32(w[i - 2], 17u) ^ sha_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = sha_rotr32(e, 6u) ^ sha_rotr32(e, 11u) ^ sha_rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = sha_rotr32(a, 2u) ^ sha_rotr32(a, 13u) ^ sha_rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void k3_sha256_init(k3_sha256_ctx *ctx) {
    if (!ctx) return;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total_bytes = 0u;
    ctx->block_len = 0u;
}

void k3_sha256_update(k3_sha256_ctx *ctx, const void *data, size_t len) {
    if (!ctx || (!data && len > 0u)) return;
    const uint8_t *p = (const uint8_t *)data;
    ctx->total_bytes += (uint64_t)len;
    if (ctx->block_len > 0u) {
        const size_t take = (len < 64u - ctx->block_len) ? len : (64u - ctx->block_len);
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            sha256_compress(ctx->state, ctx->block);
            ctx->block_len = 0u;
        }
    }
    while (len >= 64u) {
        sha256_compress(ctx->state, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->block, p, len);
        ctx->block_len = len;
    }
}

void k3_sha256_final(k3_sha256_ctx *ctx, uint8_t out_digest[32]) {
    if (!ctx || !out_digest) return;
    const uint64_t bit_len = ctx->total_bytes * UINT64_C(8);
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        memset(ctx->block + ctx->block_len, 0, 64u - ctx->block_len);
        sha256_compress(ctx->state, ctx->block);
        ctx->block_len = 0u;
    }
    memset(ctx->block + ctx->block_len, 0, 56u - ctx->block_len);
    for (int i = 0; i < 8; ++i) {
        ctx->block[56 + i] = (uint8_t)(bit_len >> (56 - i * 8));
    }
    sha256_compress(ctx->state, ctx->block);
    for (int i = 0; i < 8; ++i) {
        out_digest[i * 4 + 0] = (uint8_t)(ctx->state[i] >> 24);
        out_digest[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        out_digest[i * 4 + 2] = (uint8_t)(ctx->state[i] >>  8);
        out_digest[i * 4 + 3] = (uint8_t)(ctx->state[i]);
    }
}

void k3_sha256_bytes(const void *data, size_t len, uint8_t out_digest[32]) {
    k3_sha256_ctx ctx;
    k3_sha256_init(&ctx);
    k3_sha256_update(&ctx, data, len);
    k3_sha256_final(&ctx, out_digest);
}

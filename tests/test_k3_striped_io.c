#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "k3_striped_io.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void fill_pattern(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        buf[i] = (uint8_t)((i * 131u + (i >> 8) * 17u + 0x5au) & 0xffu);
    }
}

int main(void) {
    /* 1. Split math checks. */
    assert(k3_striped_io_compute_split(4096u, 62u, 4096u) == 0u);
    assert(k3_striped_io_compute_split(8192u, 62u, 4096u) == 4096u);
    assert(k3_striped_io_compute_split(65536u, 62u, 4096u) == 36864u);
    assert(k3_striped_io_compute_split(65536u, 50u, 4096u) == 32768u);
    assert(k3_striped_io_compute_split(65536u, 99u, 4096u) == 57344u);

    /* 2. Create two identical temporary files (simulating Drive 0 and Drive 1). */
    char p0[] = "/tmp/k3_striped_io_d0_XXXXXX";
    char p1[] = "/tmp/k3_striped_io_d1_XXXXXX";
    int fd0 = mkstemp(p0);
    int fd1 = mkstemp(p1);
    assert(fd0 >= 0 && fd1 >= 0);

    const size_t file_bytes = 256u * 1024u; /* 256 KiB */
    uint8_t *golden = (uint8_t *)malloc(file_bytes);
    assert(golden != NULL);
    fill_pattern(golden, file_bytes);
    assert(write(fd0, golden, file_bytes) == (ssize_t)file_bytes);
    assert(write(fd1, golden, file_bytes) == (ssize_t)file_bytes);

    /* 3. Allocate 4 aligned 64 KiB staging slots. */
    enum { kSlots = 4, kSlotBytes = 65536 };
    void *bufs[kSlots];
    struct iovec iovs[kSlots];
    for (int s = 0; s < kSlots; ++s) {
        assert(posix_memalign(&bufs[s], 4096u, kSlotBytes) == 0);
        memset(bufs[s], 0, kSlotBytes);
        iovs[s].iov_base = bufs[s];
        iovs[s].iov_len = kSlotBytes;
    }

    char err[256];
    k3_striped_io *io = NULL;
    assert(k3_striped_io_create(&io, iovs, kSlots, true, err, sizeof(err)));
    assert(k3_striped_io_is_dual(io));

    /* 4. Submit 4 striped reads in ONE batch at different offsets & splits. */
    k3_striped_io_req reqs[kSlots];
    for (int s = 0; s < kSlots; ++s) {
        reqs[s].fd0 = fd0;
        reqs[s].fd1 = (s == 3) ? -1 : fd1; /* slot 3 tests single-drive fallback on dual ring */
        reqs[s].offset = (uint64_t)s * kSlotBytes;
        reqs[s].bytes = kSlotBytes;
        reqs[s].min_bytes = kSlotBytes;
        reqs[s].split_bytes = (s == 3) ? 0u : k3_striped_io_compute_split(kSlotBytes, 62u, 4096u);
        reqs[s].slot = (uint16_t)s;
        reqs[s].user_data = (uint64_t)(1000 + s);
    }
    assert(k3_striped_io_submit_batch(io, reqs, kSlots, err, sizeof(err)));
    assert(k3_striped_io_inflight(io) == kSlots);

    int seen[kSlots] = {0};
    int total_done = 0;
    while (total_done < kSlots) {
        k3_striped_io_done done[kSlots];
        uint16_t got = 0u;
        assert(k3_striped_io_wait(io, done, kSlots, &got, err, sizeof(err)));
        assert(got > 0u);
        for (uint16_t i = 0u; i < got; ++i) {
            assert(done[i].result == kSlotBytes);
            assert(done[i].bytes_read == kSlotBytes);
            const uint16_t s = done[i].slot;
            assert(s < kSlots && !seen[s]);
            assert(done[i].user_data == (uint64_t)(1000 + s));
            assert(memcmp(bufs[s], golden + (size_t)s * kSlotBytes, kSlotBytes) == 0);
            seen[s] = 1;
            total_done++;
        }
    }
    assert(k3_striped_io_inflight(io) == 0u);

    /* 5. Verify short-read detection at EOF when min_bytes > actual EOF bytes. */
    k3_striped_io_req short_req;
    memset(&short_req, 0, sizeof(short_req));
    short_req.fd0 = fd0;
    short_req.fd1 = fd1;
    short_req.offset = file_bytes - 4096u;
    short_req.bytes = 16384u;
    short_req.min_bytes = 16384u;
    short_req.split_bytes = 8192u;
    short_req.slot = 0u;
    short_req.user_data = 999u;
    assert(k3_striped_io_submit(io, &short_req, err, sizeof(err)));
    k3_striped_io_done sdone[1];
    uint16_t sgot = 0u;
    assert(k3_striped_io_wait(io, sdone, 1u, &sgot, err, sizeof(err)));
    assert(sgot == 1u && sdone[0].result == -EIO);

    /* 6. Verify EOF-tolerant min_bytes succeeds cleanly. */
    short_req.min_bytes = 4096u;
    assert(k3_striped_io_submit(io, &short_req, err, sizeof(err)));
    assert(k3_striped_io_wait(io, sdone, 1u, &sgot, err, sizeof(err)));
    assert(sgot == 1u && sdone[0].result == 4096 && sdone[0].bytes_read == 4096u);
    assert(memcmp(bufs[0], golden + file_bytes - 4096u, 4096u) == 0);

    /* 7. Verify non-blocking k3_striped_io_peek works when idle and when ready. */
    sgot = 99u;
    assert(k3_striped_io_peek(io, sdone, 1u, &sgot, err, sizeof(err)));
    assert(sgot == 0u);
    assert(k3_striped_io_submit(io, &reqs[0], err, sizeof(err)));
    for (int spin = 0; spin < 10000 && sgot == 0u; ++spin) {
        assert(k3_striped_io_peek(io, sdone, 1u, &sgot, err, sizeof(err)));
        if (sgot == 0u) usleep(100);
    }
    assert(sgot == 1u && sdone[0].result == kSlotBytes && sdone[0].slot == 0u);
    assert(k3_striped_io_inflight(io) == 0u);

    k3_striped_io_drain_ignore(io);
    k3_striped_io_destroy(io);
    for (int s = 0; s < kSlots; ++s) free(bufs[s]);
    free(golden);
    close(fd0);
    close(fd1);
    unlink(p0);
    unlink(p1);
    printf("test_k3_striped_io: PASS\n");
    return 0;
}

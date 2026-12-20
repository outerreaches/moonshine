#ifndef K3_STRIPED_IO_H
#define K3_STRIPED_IO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/uio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct k3_striped_io k3_striped_io;

/*
 * One logical fixed-buffer expert read. When the ring was created with
 * dual_drive=true and fd1 >= 0 with 0 < split_bytes < bytes, the read is
 * split across fd0 [offset, offset + split_bytes) -> buf[0 .. split_bytes)
 * and fd1 [offset + split_bytes, offset + bytes) -> buf[split_bytes .. bytes)
 * on ONE unified io_uring ring (zero head-of-line blocking, 1 syscall).
 *
 * When fd1 < 0 or split_bytes == 0, it falls back cleanly to a single-drive
 * read on fd0 into buf[0 .. bytes).
 */
typedef struct {
    int      fd0;
    int      fd1;
    uint64_t offset;
    uint32_t bytes;
    uint32_t min_bytes;    /* 0 -> require full `bytes`; >0 -> minimum valid bytes (EOF-safe) */
    uint32_t split_bytes;  /* 4 KiB-aligned Drive-0 share when striping */
    uint16_t slot;         /* staging slot index in [0, slot_count) */
    uint64_t user_data;    /* opaque caller tag returned upon full slot completion */
} k3_striped_io_req;

typedef struct {
    int32_t  result;       /* >= 0: total bytes read; < 0: negative errno (or -EIO on short read) */
    uint16_t slot;
    uint64_t user_data;
    uint32_t bytes_read;
} k3_striped_io_done;

/*
 * Compute a power-of-two aligned Drive-0 split byte count for `total_bytes`
 * given `drive0_pct` in [10, 90]. Returns 0 if `total_bytes < 2 * align`
 * (too small to split cleanly).
 */
uint32_t k3_striped_io_compute_split(uint32_t total_bytes,
                                     uint32_t drive0_pct,
                                     uint32_t align);

/*
 * Create a unified single-ring striped io_uring over caller-owned aligned
 * staging buffers `slots[0..slot_count-1]`. When `dual_drive` is true, each
 * slot is registered twice (indices [0..S-1] for Drive 0 and [S..2S-1] for
 * Drive 1) so both halves execute concurrently on one ring with zero extra RAM.
 */
bool k3_striped_io_create(k3_striped_io **out,
                          const struct iovec *slots,
                          uint16_t slot_count,
                          bool dual_drive,
                          char *error,
                          size_t error_size);

bool k3_striped_io_submit(k3_striped_io *io,
                          const k3_striped_io_req *req,
                          char *error,
                          size_t error_size);

/* Submit up to `count` logical slot reads in a single io_uring_enter batch. */
bool k3_striped_io_submit_batch(k3_striped_io *io,
                                const k3_striped_io_req *reqs,
                                uint16_t count,
                                char *error,
                                size_t error_size);

/*
 * Wait until at least one logical slot has completed all of its drive halves,
 * returning up to `capacity` fully-assembled slot completions.
 */
bool k3_striped_io_wait(k3_striped_io *io,
                        k3_striped_io_done *done,
                        uint16_t capacity,
                        uint16_t *done_count,
                        char *error,
                        size_t error_size);

/*
 * Non-blocking userspace peek of already-completed logical slots (zero syscall).
 * Returns true with *done_count == 0 when no logical slot has finished yet.
 */
bool k3_striped_io_peek(k3_striped_io *io,
                        k3_striped_io_done *done,
                        uint16_t capacity,
                        uint16_t *done_count,
                        char *error,
                        size_t error_size);

uint16_t k3_striped_io_inflight(const k3_striped_io *io);
bool k3_striped_io_is_dual(const k3_striped_io *io);
void k3_striped_io_drain_ignore(k3_striped_io *io);
void k3_striped_io_destroy(k3_striped_io *io);

#ifdef __cplusplus
}
#endif

#endif

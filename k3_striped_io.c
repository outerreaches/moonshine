#include "k3_striped_io.h"

#include "k3_io_uring.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    bool     active;
    uint8_t  parts_left;
    uint32_t expected_d0;
    uint32_t expected_d1;
    uint32_t min_d0;
    uint32_t min_d1;
    uint32_t bytes_accum;
    int32_t  err_code;
    uint64_t user_data;
} striped_slot_state;

struct k3_striped_io {
    k3_io_uring        *ring;
    uint16_t            slot_count;
    bool                dual_drive;
    uint16_t            inflight_slots;
    striped_slot_state *slots;
    k3_striped_io_done *ready_q;
    uint16_t            ready_head;
    uint16_t            ready_count;
};

static void striped_err(char *error, size_t size, const char *msg) {
    if (error && size) {
        snprintf(error, size, "%s", msg);
    }
}

uint32_t k3_striped_io_compute_split(uint32_t total_bytes,
                                     uint32_t drive0_pct,
                                     uint32_t align) {
    if (align == 0u || (align & (align - 1u)) != 0u) return 0u;
    if (drive0_pct < 10u) drive0_pct = 10u;
    if (drive0_pct > 90u) drive0_pct = 90u;
    if (total_bytes < 2u * align) return 0u;
    uint32_t sp = (uint32_t)(((uint64_t)total_bytes * (uint64_t)drive0_pct) / 100u);
    sp &= ~(align - 1u);
    if (sp < align) sp = align;
    if (sp > total_bytes - align) sp = total_bytes - align;
    return sp;
}

void k3_striped_io_destroy(k3_striped_io *io) {
    if (!io) return;
    k3_io_uring_destroy(io->ring);
    free(io->slots);
    free(io->ready_q);
    free(io);
}

bool k3_striped_io_create(k3_striped_io **out,
                          const struct iovec *slots,
                          uint16_t slot_count,
                          bool dual_drive,
                          char *error,
                          size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (out) *out = NULL;
    if (!out || !slots || slot_count == 0u || slot_count > 1024u) {
        striped_err(error, error_size, "invalid k3_striped_io_create arguments");
        return false;
    }

    k3_striped_io *io = (k3_striped_io *)calloc(1u, sizeof(*io));
    if (!io) {
        striped_err(error, error_size, "OOM allocating k3_striped_io");
        return false;
    }
    io->slot_count = slot_count;
    io->dual_drive = dual_drive;
    io->slots = (striped_slot_state *)calloc(slot_count, sizeof(*io->slots));
    io->ready_q = (k3_striped_io_done *)calloc(slot_count, sizeof(*io->ready_q));
    if (!io->slots || !io->ready_q) {
        striped_err(error, error_size, "OOM allocating k3_striped_io tables");
        k3_striped_io_destroy(io);
        return false;
    }

    const uint16_t reg_count = dual_drive ? (uint16_t)(slot_count * 2u) : slot_count;
    struct iovec *iovs = (struct iovec *)malloc((size_t)reg_count * sizeof(*iovs));
    if (!iovs) {
        striped_err(error, error_size, "OOM allocating iovec table");
        k3_striped_io_destroy(io);
        return false;
    }
    for (uint16_t s = 0u; s < slot_count; ++s) {
        iovs[s] = slots[s];
        if (dual_drive) {
            iovs[slot_count + s] = slots[s];
        }
    }
    const bool ok = k3_io_uring_create(&io->ring, iovs, reg_count, error, error_size);
    free(iovs);
    if (!ok) {
        k3_striped_io_destroy(io);
        return false;
    }
    *out = io;
    return true;
}

bool k3_striped_io_submit_batch(k3_striped_io *io,
                                const k3_striped_io_req *reqs,
                                uint16_t count,
                                char *error,
                                size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!io || !reqs || count == 0u || count > io->slot_count) {
        striped_err(error, error_size, "invalid k3_striped_io_submit_batch arguments");
        return false;
    }

    const uint16_t max_sqes = (uint16_t)(count * 2u);
    k3_io_request stack_reqs[64];
    uint64_t stack_boffs[64];
    k3_io_request *io_reqs = stack_reqs;
    uint64_t *io_boffs = stack_boffs;
    if (max_sqes > 64u) {
        io_reqs = (k3_io_request *)malloc((size_t)max_sqes * sizeof(*io_reqs));
        io_boffs = (uint64_t *)malloc((size_t)max_sqes * sizeof(*io_boffs));
        if (!io_reqs || !io_boffs) {
            free(io_reqs);
            free(io_boffs);
            striped_err(error, error_size, "OOM allocating striped submit batch");
            return false;
        }
    }

    /* Validate all slots before mutating any state. */
    for (uint16_t i = 0u; i < count; ++i) {
        const k3_striped_io_req *r = &reqs[i];
        if (r->fd0 < 0 || r->bytes == 0u || r->slot >= io->slot_count ||
            io->slots[r->slot].active) {
            if (io_reqs != stack_reqs) { free(io_reqs); free(io_boffs); }
            striped_err(error, error_size, "invalid or busy striped_io slot");
            return false;
        }
        for (uint16_t j = 0u; j < i; ++j) {
            if (reqs[j].slot == r->slot) {
                if (io_reqs != stack_reqs) { free(io_reqs); free(io_boffs); }
                striped_err(error, error_size, "duplicate slot in striped_io batch");
                return false;
            }
        }
    }

    uint16_t sqe_n = 0u;
    for (uint16_t i = 0u; i < count; ++i) {
        const k3_striped_io_req *r = &reqs[i];
        const uint32_t min_total = (r->min_bytes > 0u && r->min_bytes <= r->bytes)
                                       ? r->min_bytes
                                       : r->bytes;
        const bool do_split = (io->dual_drive && r->fd1 >= 0 &&
                               r->split_bytes > 0u && r->split_bytes < r->bytes);
        if (do_split) {
            const uint32_t d0_len = r->split_bytes;
            const uint32_t d1_len = r->bytes - d0_len;
            io_reqs[sqe_n].fd = r->fd0;
            io_reqs[sqe_n].offset = r->offset;
            io_reqs[sqe_n].bytes = d0_len;
            io_reqs[sqe_n].buffer_index = r->slot;
            io_reqs[sqe_n].user_data = r->slot;
            io_boffs[sqe_n] = 0u;
            sqe_n++;

            io_reqs[sqe_n].fd = r->fd1;
            io_reqs[sqe_n].offset = r->offset + d0_len;
            io_reqs[sqe_n].bytes = d1_len;
            io_reqs[sqe_n].buffer_index = (uint16_t)(io->slot_count + r->slot);
            io_reqs[sqe_n].user_data = r->slot;
            io_boffs[sqe_n] = d0_len;
            sqe_n++;
        } else {
            io_reqs[sqe_n].fd = r->fd0;
            io_reqs[sqe_n].offset = r->offset;
            io_reqs[sqe_n].bytes = r->bytes;
            io_reqs[sqe_n].buffer_index = r->slot;
            io_reqs[sqe_n].user_data = r->slot;
            io_boffs[sqe_n] = 0u;
            sqe_n++;
        }
        (void)min_total;
    }

    const bool ok = k3_io_uring_submit_batch_at(
        io->ring, io_reqs, io_boffs, sqe_n, error, error_size);
    if (io_reqs != stack_reqs) {
        free(io_reqs);
        free(io_boffs);
    }
    if (!ok) return false;

    for (uint16_t i = 0u; i < count; ++i) {
        const k3_striped_io_req *r = &reqs[i];
        const uint32_t min_total = (r->min_bytes > 0u && r->min_bytes <= r->bytes)
                                       ? r->min_bytes
                                       : r->bytes;
        const bool do_split = (io->dual_drive && r->fd1 >= 0 &&
                               r->split_bytes > 0u && r->split_bytes < r->bytes);
        striped_slot_state *st = &io->slots[r->slot];
        st->active = true;
        st->bytes_accum = 0u;
        st->err_code = 0;
        st->user_data = r->user_data;
        if (do_split) {
            st->parts_left = 2u;
            st->expected_d0 = r->split_bytes;
            st->expected_d1 = r->bytes - r->split_bytes;
            st->min_d0 = (min_total < r->split_bytes) ? min_total : r->split_bytes;
            st->min_d1 = (min_total > r->split_bytes) ? (min_total - r->split_bytes) : 0u;
        } else {
            st->parts_left = 1u;
            st->expected_d0 = r->bytes;
            st->expected_d1 = 0u;
            st->min_d0 = min_total;
            st->min_d1 = 0u;
        }
        io->inflight_slots++;
    }
    return true;
}

bool k3_striped_io_submit(k3_striped_io *io,
                          const k3_striped_io_req *req,
                          char *error,
                          size_t error_size) {
    return k3_striped_io_submit_batch(io, req, 1u, error, error_size);
}

static void push_ready(k3_striped_io *io, const k3_striped_io_done *item) {
    const uint16_t idx = (uint16_t)((io->ready_head + io->ready_count) % io->slot_count);
    io->ready_q[idx] = *item;
    io->ready_count++;
}

static bool ingest_raw_completions(k3_striped_io *io,
                                   const k3_io_completion *comps,
                                   uint16_t got,
                                   char *error,
                                   size_t error_size) {
    for (uint16_t i = 0u; i < got; ++i) {
        const uint16_t slot = (uint16_t)comps[i].user_data;
        if (slot >= io->slot_count || !io->slots[slot].active) {
            striped_err(error, error_size, "striped_io completion for inactive slot");
            return false;
        }
        const bool is_d1 = (comps[i].buffer_index >= io->slot_count);
        striped_slot_state *st = &io->slots[slot];
        const uint32_t min_need = is_d1 ? st->min_d1 : st->min_d0;
        if (comps[i].result < 0) {
            if (st->err_code == 0) st->err_code = comps[i].result;
        } else {
            const uint32_t got_b = (uint32_t)comps[i].result;
            st->bytes_accum += got_b;
            if (got_b < min_need && st->err_code == 0) {
                st->err_code = -EIO;
            }
        }
        if (--st->parts_left == 0u) {
            k3_striped_io_done item;
            item.slot = slot;
            item.user_data = st->user_data;
            item.bytes_read = st->bytes_accum;
            item.result = (st->err_code != 0) ? st->err_code : (int32_t)st->bytes_accum;
            st->active = false;
            io->inflight_slots--;
            push_ready(io, &item);
        }
    }
    return true;
}

static uint16_t pop_ready(k3_striped_io *io, k3_striped_io_done *done, uint16_t capacity) {
    uint16_t out_n = 0u;
    while (io->ready_count > 0u && out_n < capacity) {
        done[out_n++] = io->ready_q[io->ready_head];
        io->ready_head = (uint16_t)((io->ready_head + 1u) % io->slot_count);
        io->ready_count--;
    }
    return out_n;
}

bool k3_striped_io_wait(k3_striped_io *io,
                        k3_striped_io_done *done,
                        uint16_t capacity,
                        uint16_t *done_count,
                        char *error,
                        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (done_count) *done_count = 0u;
    if (!io || !done || capacity == 0u || !done_count ||
        (io->inflight_slots == 0u && io->ready_count == 0u)) {
        striped_err(error, error_size, "invalid k3_striped_io_wait arguments");
        return false;
    }

    while (io->ready_count == 0u) {
        k3_io_completion comps[64];
        uint16_t got = 0u;
        if (!k3_io_uring_wait(io->ring, comps, 64u, &got, error, error_size)) {
            return false;
        }
        if (!ingest_raw_completions(io, comps, got, error, error_size)) {
            return false;
        }
    }

    *done_count = pop_ready(io, done, capacity);
    return true;
}

bool k3_striped_io_peek(k3_striped_io *io,
                        k3_striped_io_done *done,
                        uint16_t capacity,
                        uint16_t *done_count,
                        char *error,
                        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (done_count) *done_count = 0u;
    if (!io || !done || capacity == 0u || !done_count) {
        striped_err(error, error_size, "invalid k3_striped_io_peek arguments");
        return false;
    }
    while (io->inflight_slots > 0u) {
        k3_io_completion comps[64];
        uint16_t got = 0u;
        if (!k3_io_uring_peek(io->ring, comps, 64u, &got, error, error_size)) {
            return false;
        }
        if (got == 0u) break;
        if (!ingest_raw_completions(io, comps, got, error, error_size)) {
            return false;
        }
    }
    *done_count = pop_ready(io, done, capacity);
    return true;
}

uint16_t k3_striped_io_inflight(const k3_striped_io *io) {
    return io ? io->inflight_slots : 0u;
}

bool k3_striped_io_is_dual(const k3_striped_io *io) {
    return io ? io->dual_drive : false;
}

void k3_striped_io_drain_ignore(k3_striped_io *io) {
    if (!io || !io->ring) return;
    k3_io_completion tmp[64];
    char dummy[32];
    while (k3_io_uring_outstanding(io->ring) > 0u) {
        uint16_t got = 0u;
        if (!k3_io_uring_wait(io->ring, tmp, 64u, &got, dummy, sizeof(dummy)) || got == 0u) {
            break;
        }
    }
    for (uint16_t s = 0u; s < io->slot_count; ++s) {
        io->slots[s].active = false;
        io->slots[s].parts_left = 0u;
    }
    io->inflight_slots = 0u;
    io->ready_head = 0u;
    io->ready_count = 0u;
}

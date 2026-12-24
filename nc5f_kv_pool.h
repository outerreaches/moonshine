#ifndef NC5F_KV_POOL_H
#define NC5F_KV_POOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Paged 256-token DSA KV + Lightning Indexer block allocator.
 *
 * Pure C with zero GPU dependencies so it can be unit-tested deterministically on CPU
 * and shared across Mistral 5 Flash (nc5f), Mistral 5 Nano (nc5n), and future lanes.
 *
 * Page size 256 aligns exactly with 4 x 64-KV indexer threadblocks so every
 * dsa_indexer_scores_tile_kernel block stays strictly inside one physical page.
 */
#define NC5F_KV_PAGE_SIZE  256u
#define NC5F_KV_PAGE_SHIFT 8u
#define NC5F_KV_PAGE_MASK  255u

static inline uint32_t nc5f_kv_pages_for_tokens(uint32_t n_tokens)
{
    if (n_tokens == 0u) return 0u;
    return ((n_tokens - 1u) >> NC5F_KV_PAGE_SHIFT) + 1u;
}

typedef struct {
    uint32_t  total_pages;
    uint32_t  free_count;
    uint16_t *refcount;    /* [total_pages]: 0 = free, >=1 = active references */
    int32_t  *free_stack;  /* [total_pages]: LIFO stack of free physical page IDs */
} nc5f_kv_pool;

bool nc5f_kv_pool_init(nc5f_kv_pool *pool, uint32_t total_pages);
void nc5f_kv_pool_free(nc5f_kv_pool *pool);
void nc5f_kv_pool_reset(nc5f_kv_pool *pool);

/* Deterministically shuffle the free page stack (for fragmented page-table bit-exactness tests). */
void nc5f_kv_pool_shuffle_free(nc5f_kv_pool *pool, uint64_t seed);

/*
 * Ensure block_table[0..need_pages-1] holds allocated physical pages.
 * Atomic: if insufficient free pages exist or need_pages > bt_cap, leaves pool & bt unchanged
 * and returns false. If need_pages <= *cur_pages, succeeds immediately as a no-op.
 */
bool nc5f_kv_pool_ensure_pages(nc5f_kv_pool *pool,
                               int32_t      *block_table,
                               uint32_t      bt_cap,
                               uint32_t     *cur_pages,
                               uint32_t      need_pages);

/*
 * Truncate a slot's block table from *cur_pages down to keep_pages.
 * Decrements refcounts on released pages and returns any page hitting refcount==0
 * to the free stack. Sets released block_table entries to -1.
 */
void nc5f_kv_pool_truncate_pages(nc5f_kv_pool *pool,
                                 int32_t      *block_table,
                                 uint32_t     *cur_pages,
                                 uint32_t      keep_pages);

/* Release all pages held by a slot (equivalent to truncate_pages(..., 0)). */
void nc5f_kv_pool_release_all(nc5f_kv_pool *pool,
                              int32_t      *block_table,
                              uint32_t     *cur_pages);

/*
 * Copy-on-Write fork: share src_bt[0..src_pages-1] into dst_bt by incrementing refcounts.
 * Any previously held pages in dst_bt are released first.
 */
bool nc5f_kv_pool_fork_cow(nc5f_kv_pool  *pool,
                           int32_t       *dst_bt,
                           uint32_t       dst_cap,
                           uint32_t      *dst_pages,
                           const int32_t *src_bt,
                           uint32_t       src_pages);

/*
 * Detach a shared CoW page before writing to it.
 * - If refcount == 1: succeeds with *out_src_phys == *out_dst_phys == bt[logical_page] (no copy needed).
 * - If refcount > 1: allocates a fresh physical page, decrements old refcount, updates
 *   bt[logical_page] = dst_phys, and returns (*out_src_phys, *out_dst_phys) so caller can copy 1 page D2D.
 * - Returns false (leaving state unchanged) if pool has no free page.
 */
bool nc5f_kv_pool_cow_detach_page(nc5f_kv_pool *pool,
                                  int32_t      *block_table,
                                  uint32_t      cur_pages,
                                  uint32_t      logical_page,
                                  int32_t      *out_src_phys,
                                  int32_t      *out_dst_phys);

uint32_t nc5f_kv_pool_used_pages(const nc5f_kv_pool *pool);
uint32_t nc5f_kv_pool_free_pages(const nc5f_kv_pool *pool);

/* Validate internal consistency (for unit tests and debug assertions). */
bool nc5f_kv_pool_check_invariants(const nc5f_kv_pool *pool);

#ifdef __cplusplus
}
#endif

#endif

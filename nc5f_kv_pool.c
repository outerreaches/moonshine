#include "nc5f_kv_pool.h"

#include <stdlib.h>
#include <string.h>

bool nc5f_kv_pool_init(nc5f_kv_pool *pool, uint32_t total_pages)
{
    if (!pool || total_pages == 0u) return false;
    memset(pool, 0, sizeof *pool);
    pool->refcount = (uint16_t *)calloc(total_pages, sizeof(uint16_t));
    pool->free_stack = (int32_t *)malloc((size_t)total_pages * sizeof(int32_t));
    if (!pool->refcount || !pool->free_stack) {
        nc5f_kv_pool_free(pool);
        return false;
    }
    pool->total_pages = total_pages;
    nc5f_kv_pool_reset(pool);
    return true;
}

void nc5f_kv_pool_free(nc5f_kv_pool *pool)
{
    if (!pool) return;
    free(pool->refcount);
    free(pool->free_stack);
    memset(pool, 0, sizeof *pool);
}

void nc5f_kv_pool_reset(nc5f_kv_pool *pool)
{
    if (!pool || !pool->refcount || !pool->free_stack) return;
    memset(pool->refcount, 0, (size_t)pool->total_pages * sizeof(uint16_t));
    /* Populate stack so initial pops yield deterministic ascending pages 0, 1, 2, ... */
    for (uint32_t i = 0u; i < pool->total_pages; ++i) {
        pool->free_stack[i] = (int32_t)(pool->total_pages - 1u - i);
    }
    pool->free_count = pool->total_pages;
}

void nc5f_kv_pool_shuffle_free(nc5f_kv_pool *pool, uint64_t seed)
{
    if (!pool || !pool->free_stack || pool->free_count <= 1u) return;
    uint64_t x = seed ? seed : UINT64_C(0x9e3779b97f4a7c15);
    for (uint32_t i = pool->free_count - 1u; i > 0u; --i) {
        /* SplitMix64 step */
        x += UINT64_C(0x9e3779b97f4a7c15);
        uint64_t z = x;
        z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
        z ^= (z >> 31u);
        const uint32_t j = (uint32_t)(z % (uint64_t)(i + 1u));
        const int32_t tmp = pool->free_stack[i];
        pool->free_stack[i] = pool->free_stack[j];
        pool->free_stack[j] = tmp;
    }
}

bool nc5f_kv_pool_ensure_pages(nc5f_kv_pool *pool,
                               int32_t      *block_table,
                               uint32_t      bt_cap,
                               uint32_t     *cur_pages,
                               uint32_t      need_pages)
{
    if (!pool || !block_table || !cur_pages) return false;
    if (need_pages > bt_cap || need_pages > pool->total_pages) return false;
    const uint32_t cur = *cur_pages;
    if (need_pages <= cur) return true;
    const uint32_t delta = need_pages - cur;
    if (delta > pool->free_count) return false;

    for (uint32_t i = cur; i < need_pages; ++i) {
        const int32_t phys = pool->free_stack[--pool->free_count];
        pool->refcount[phys] = 1u;
        block_table[i] = phys;
    }
    *cur_pages = need_pages;
    return true;
}

void nc5f_kv_pool_truncate_pages(nc5f_kv_pool *pool,
                                 int32_t      *block_table,
                                 uint32_t     *cur_pages,
                                 uint32_t      keep_pages)
{
    if (!pool || !block_table || !cur_pages) return;
    const uint32_t cur = *cur_pages;
    if (keep_pages >= cur) return;

    /* Release in reverse order so immediate re-allocation sees cache-warm LIFO locality. */
    for (uint32_t i = cur; i > keep_pages; --i) {
        const int32_t phys = block_table[i - 1u];
        block_table[i - 1u] = -1;
        if (phys >= 0 && (uint32_t)phys < pool->total_pages && pool->refcount[phys] > 0u) {
            pool->refcount[phys]--;
            if (pool->refcount[phys] == 0u) {
                pool->free_stack[pool->free_count++] = phys;
            }
        }
    }
    *cur_pages = keep_pages;
}

void nc5f_kv_pool_release_all(nc5f_kv_pool *pool,
                              int32_t      *block_table,
                              uint32_t     *cur_pages)
{
    nc5f_kv_pool_truncate_pages(pool, block_table, cur_pages, 0u);
}

bool nc5f_kv_pool_fork_cow(nc5f_kv_pool  *pool,
                           int32_t       *dst_bt,
                           uint32_t       dst_cap,
                           uint32_t      *dst_pages,
                           const int32_t *src_bt,
                           uint32_t       src_pages)
{
    if (!pool || !dst_bt || !dst_pages || (src_pages > 0u && !src_bt)) return false;
    if (src_pages > dst_cap || src_pages > pool->total_pages) return false;

    for (uint32_t i = 0u; i < src_pages; ++i) {
        const int32_t phys = src_bt[i];
        if (phys < 0 || (uint32_t)phys >= pool->total_pages) return false;
        if (pool->refcount[phys] == 0u || pool->refcount[phys] == UINT16_MAX) return false;
    }

    nc5f_kv_pool_release_all(pool, dst_bt, dst_pages);
    for (uint32_t i = 0u; i < src_pages; ++i) {
        const int32_t phys = src_bt[i];
        pool->refcount[phys]++;
        dst_bt[i] = phys;
    }
    *dst_pages = src_pages;
    return true;
}

bool nc5f_kv_pool_cow_detach_page(nc5f_kv_pool *pool,
                                  int32_t      *block_table,
                                  uint32_t      cur_pages,
                                  uint32_t      logical_page,
                                  int32_t      *out_src_phys,
                                  int32_t      *out_dst_phys)
{
    if (!pool || !block_table || logical_page >= cur_pages || !out_src_phys || !out_dst_phys) {
        return false;
    }
    const int32_t src = block_table[logical_page];
    if (src < 0 || (uint32_t)src >= pool->total_pages || pool->refcount[src] == 0u) {
        return false;
    }
    if (pool->refcount[src] == 1u) {
        *out_src_phys = src;
        *out_dst_phys = src;
        return true;
    }
    if (pool->free_count == 0u) return false;

    const int32_t dst = pool->free_stack[--pool->free_count];
    pool->refcount[src]--;
    pool->refcount[dst] = 1u;
    block_table[logical_page] = dst;
    *out_src_phys = src;
    *out_dst_phys = dst;
    return true;
}

uint32_t nc5f_kv_pool_used_pages(const nc5f_kv_pool *pool)
{
    if (!pool || pool->free_count > pool->total_pages) return 0u;
    return pool->total_pages - pool->free_count;
}

uint32_t nc5f_kv_pool_free_pages(const nc5f_kv_pool *pool)
{
    return pool ? pool->free_count : 0u;
}

bool nc5f_kv_pool_check_invariants(const nc5f_kv_pool *pool)
{
    if (!pool || pool->total_pages == 0u || !pool->refcount || !pool->free_stack) return false;
    if (pool->free_count > pool->total_pages) return false;

    uint8_t *seen_free = (uint8_t *)calloc(pool->total_pages, 1u);
    if (!seen_free) return false;

    bool ok = true;
    for (uint32_t i = 0u; i < pool->free_count; ++i) {
        const int32_t p = pool->free_stack[i];
        if (p < 0 || (uint32_t)p >= pool->total_pages || seen_free[p] || pool->refcount[p] != 0u) {
            ok = false;
            break;
        }
        seen_free[p] = 1u;
    }
    if (ok) {
        uint32_t active_unique = 0u;
        for (uint32_t p = 0u; p < pool->total_pages; ++p) {
            if (pool->refcount[p] > 0u) {
                if (seen_free[p]) { ok = false; break; }
                active_unique++;
            } else {
                if (!seen_free[p]) { ok = false; break; }
            }
        }
        if (active_unique + pool->free_count != pool->total_pages) ok = false;
    }
    free(seen_free);
    return ok;
}

#include "nc5f_kv_pool.h"
#include "k3_sha256.h"

#include <stdlib.h>
#include <string.h>

enum {
    RADIX_EMPTY = -1,
    RADIX_TOMBSTONE = -2,
};

static inline uint32_t hash_slot0(const nc5f_kv_page_hash *h, uint32_t mask)
{
    uint64_t v = 0u;
    memcpy(&v, h->bytes, sizeof v);
    v ^= v >> 33u;
    v *= UINT64_C(0xff51afd7ed558ccd);
    v ^= v >> 33u;
    return (uint32_t)(v & (uint64_t)mask);
}

static inline bool hash_equal(const nc5f_kv_page_hash *a, const nc5f_kv_page_hash *b)
{
    return memcmp(a->bytes, b->bytes, 32u) == 0;
}

static void put_u32_le(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xffu);
    out[1] = (uint8_t)((v >> 8u) & 0xffu);
    out[2] = (uint8_t)((v >> 16u) & 0xffu);
    out[3] = (uint8_t)((v >> 24u) & 0xffu);
}

void nc5f_kv_page_compute_hash(const nc5f_kv_page_hash *parent_hash_opt,
                               const uint32_t          *page_tokens_256,
                               uint32_t                 page_idx,
                               const nc5f_vision_span  *spans_opt,
                               size_t                   n_spans,
                               nc5f_kv_page_hash       *out_hash)
{
    if (!out_hash || !page_tokens_256) return;
    k3_sha256_ctx ctx;
    k3_sha256_init(&ctx);
    static const char kDomain[] = "NC5F_RKV1";
    k3_sha256_update(&ctx, kDomain, 9u);
    uint8_t u4[4];
    put_u32_le(u4, page_idx);
    k3_sha256_update(&ctx, u4, 4u);
    if (parent_hash_opt) {
        k3_sha256_update(&ctx, parent_hash_opt->bytes, 32u);
    } else {
        uint8_t zeros[32] = {0};
        k3_sha256_update(&ctx, zeros, 32u);
    }
    uint8_t tok_le[NC5F_KV_PAGE_SIZE * 4u];
    for (uint32_t i = 0u; i < NC5F_KV_PAGE_SIZE; ++i) {
        put_u32_le(tok_le + i * 4u, page_tokens_256[i]);
    }
    k3_sha256_update(&ctx, tok_le, sizeof tok_le);

    const uint32_t page_lo = page_idx << NC5F_KV_PAGE_SHIFT;
    const uint32_t page_hi = page_lo + NC5F_KV_PAGE_SIZE;
    uint32_t ov_count = 0u;
    if (spans_opt && n_spans > 0u) {
        for (size_t i = 0u; i < n_spans; ++i) {
            const uint32_t s_lo = spans_opt[i].start_pos;
            const uint32_t s_hi = s_lo + spans_opt[i].n_tokens;
            if (spans_opt[i].n_tokens > 0u && s_lo < page_hi && s_hi > page_lo) {
                k3_sha256_update(&ctx, spans_opt[i].sha256, 32u);
                put_u32_le(u4, s_lo);
                k3_sha256_update(&ctx, u4, 4u);
                put_u32_le(u4, spans_opt[i].n_tokens);
                k3_sha256_update(&ctx, u4, 4u);
                ov_count++;
            }
        }
    }
    put_u32_le(u4, ov_count);
    k3_sha256_update(&ctx, u4, 4u);
    k3_sha256_final(&ctx, out_hash->bytes);
}

static void radix_clear(nc5f_kv_pool *pool)
{
    if (!pool || !pool->radix_slots) return;
    for (uint32_t i = 0u; i < pool->radix_cap; ++i) {
        pool->radix_slots[i] = RADIX_EMPTY;
    }
    if (pool->has_hash) {
        memset(pool->has_hash, 0, (size_t)pool->total_pages * sizeof(bool));
    }
    pool->radix_entries = 0u;
    pool->radix_tombstones = 0u;
}

static void radix_rehash_clean(nc5f_kv_pool *pool)
{
    if (!pool || !pool->radix_slots || pool->radix_cap == 0u) return;
    const uint32_t mask = pool->radix_cap - 1u;
    for (uint32_t i = 0u; i < pool->radix_cap; ++i) {
        pool->radix_slots[i] = RADIX_EMPTY;
    }
    pool->radix_entries = 0u;
    pool->radix_tombstones = 0u;
    for (uint32_t p = 0u; p < pool->total_pages; ++p) {
        if (!pool->has_hash[p] || pool->refcount[p] == 0u) {
            pool->has_hash[p] = false;
            continue;
        }
        uint32_t slot = hash_slot0(&pool->page_hash[p], mask);
        while (pool->radix_slots[slot] >= 0) {
            slot = (slot + 1u) & mask;
        }
        pool->radix_slots[slot] = (int32_t)p;
        pool->radix_entries++;
    }
}

void nc5f_kv_pool_radix_unpublish_phys(nc5f_kv_pool *pool, int32_t phys)
{
    if (!pool || !pool->radix_slots || !pool->has_hash ||
        phys < 0 || (uint32_t)phys >= pool->total_pages) {
        return;
    }
    if (!pool->has_hash[phys]) return;
    const uint32_t mask = pool->radix_cap - 1u;
    uint32_t slot = hash_slot0(&pool->page_hash[phys], mask);
    for (uint32_t step = 0u; step < pool->radix_cap; ++step) {
        const int32_t cur = pool->radix_slots[slot];
        if (cur == RADIX_EMPTY) break;
        if (cur == phys) {
            pool->radix_slots[slot] = RADIX_TOMBSTONE;
            if (pool->radix_entries > 0u) pool->radix_entries--;
            pool->radix_tombstones++;
            break;
        }
        slot = (slot + 1u) & mask;
    }
    pool->has_hash[phys] = false;
    if ((pool->radix_entries + pool->radix_tombstones) * 4u >= pool->radix_cap * 3u) {
        radix_rehash_clean(pool);
    }
}

int32_t nc5f_kv_pool_radix_lookup(const nc5f_kv_pool      *pool,
                                  const nc5f_kv_page_hash *hash)
{
    if (!pool || !hash || !pool->radix_slots || pool->radix_cap == 0u || pool->radix_entries == 0u) {
        return -1;
    }
    const uint32_t mask = pool->radix_cap - 1u;
    uint32_t slot = hash_slot0(hash, mask);
    for (uint32_t step = 0u; step < pool->radix_cap; ++step) {
        const int32_t cur = pool->radix_slots[slot];
        if (cur == RADIX_EMPTY) return -1;
        if (cur >= 0 && (uint32_t)cur < pool->total_pages &&
            pool->has_hash[cur] && pool->refcount[cur] > 0u &&
            hash_equal(&pool->page_hash[cur], hash)) {
            return cur;
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

static void radix_insert_phys(nc5f_kv_pool *pool, int32_t phys, const nc5f_kv_page_hash *hash)
{
    if (pool->has_hash[phys]) {
        if (hash_equal(&pool->page_hash[phys], hash)) return;
        nc5f_kv_pool_radix_unpublish_phys(pool, phys);
    }
    if ((pool->radix_entries + pool->radix_tombstones + 1u) * 4u >= pool->radix_cap * 3u) {
        radix_rehash_clean(pool);
    }
    const uint32_t mask = pool->radix_cap - 1u;
    uint32_t slot = hash_slot0(hash, mask);
    int32_t first_tomb = -1;
    for (uint32_t step = 0u; step < pool->radix_cap; ++step) {
        const int32_t cur = pool->radix_slots[slot];
        if (cur == RADIX_EMPTY) {
            const uint32_t dst = (first_tomb >= 0) ? (uint32_t)first_tomb : slot;
            if (first_tomb >= 0 && pool->radix_tombstones > 0u) pool->radix_tombstones--;
            pool->radix_slots[dst] = phys;
            pool->has_hash[phys] = true;
            pool->page_hash[phys] = *hash;
            pool->radix_entries++;
            return;
        }
        if (cur == RADIX_TOMBSTONE && first_tomb < 0) {
            first_tomb = (int32_t)slot;
        }
        slot = (slot + 1u) & mask;
    }
    /* Table saturated by tombstones only (should be prevented by rehash above). */
    radix_rehash_clean(pool);
    slot = hash_slot0(hash, mask);
    while (pool->radix_slots[slot] >= 0) {
        slot = (slot + 1u) & mask;
    }
    pool->radix_slots[slot] = phys;
    pool->has_hash[phys] = true;
    pool->page_hash[phys] = *hash;
    pool->radix_entries++;
}

bool nc5f_kv_pool_init(nc5f_kv_pool *pool, uint32_t total_pages)
{
    if (!pool || total_pages == 0u) return false;
    memset(pool, 0, sizeof *pool);
    uint32_t rcap = 16u;
    while (rcap < total_pages * 2u) {
        if (rcap > (UINT32_MAX >> 1u)) return false;
        rcap <<= 1u;
    }
    pool->refcount = (uint16_t *)calloc(total_pages, sizeof(uint16_t));
    pool->free_stack = (int32_t *)malloc((size_t)total_pages * sizeof(int32_t));
    pool->has_hash = (bool *)calloc(total_pages, sizeof(bool));
    pool->page_hash = (nc5f_kv_page_hash *)calloc(total_pages, sizeof(nc5f_kv_page_hash));
    pool->radix_slots = (int32_t *)malloc((size_t)rcap * sizeof(int32_t));
    if (!pool->refcount || !pool->free_stack || !pool->has_hash ||
        !pool->page_hash || !pool->radix_slots) {
        nc5f_kv_pool_free(pool);
        return false;
    }
    pool->total_pages = total_pages;
    pool->radix_cap = rcap;
    nc5f_kv_pool_reset(pool);
    return true;
}

void nc5f_kv_pool_free(nc5f_kv_pool *pool)
{
    if (!pool) return;
    free(pool->refcount);
    free(pool->free_stack);
    free(pool->has_hash);
    free(pool->page_hash);
    free(pool->radix_slots);
    memset(pool, 0, sizeof *pool);
}

void nc5f_kv_pool_reset(nc5f_kv_pool *pool)
{
    if (!pool || !pool->refcount || !pool->free_stack) return;
    memset(pool->refcount, 0, (size_t)pool->total_pages * sizeof(uint16_t));
    radix_clear(pool);
    /* Populate stack so initial pops yield deterministic ascending pages 0, 1, 2, ... */
    for (uint32_t i = 0u; i < pool->total_pages; ++i) {
        pool->free_stack[i] = (int32_t)(pool->total_pages - 1u - i);
    }
    pool->free_count = pool->total_pages;
    pool->radix_dedup_hits = 0u;
    pool->cow_detaches = 0u;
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
        pool->has_hash[phys] = false;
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
                nc5f_kv_pool_radix_unpublish_phys(pool, phys);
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
        /* Exclusive page about to be mutated in place: unpublish from radix index first! */
        nc5f_kv_pool_radix_unpublish_phys(pool, src);
        *out_src_phys = src;
        *out_dst_phys = src;
        return true;
    }
    if (pool->free_count == 0u) return false;

    const int32_t dst = pool->free_stack[--pool->free_count];
    pool->refcount[src]--;
    pool->refcount[dst] = 1u;
    pool->has_hash[dst] = false;
    block_table[logical_page] = dst;
    pool->cow_detaches++;
    *out_src_phys = src;
    *out_dst_phys = dst;
    return true;
}

bool nc5f_kv_pool_radix_publish_or_dedup(nc5f_kv_pool            *pool,
                                         int32_t                 *block_table,
                                         uint32_t                 cur_pages,
                                         uint32_t                 logical_page,
                                         const nc5f_kv_page_hash *hash,
                                         bool                    *out_deduped)
{
    if (out_deduped) *out_deduped = false;
    if (!pool || !block_table || !hash || logical_page >= cur_pages) return false;
    const int32_t my_phys = block_table[logical_page];
    if (my_phys < 0 || (uint32_t)my_phys >= pool->total_pages || pool->refcount[my_phys] == 0u) {
        return false;
    }
    const int32_t existing = nc5f_kv_pool_radix_lookup(pool, hash);
    if (existing >= 0) {
        if (existing == my_phys) {
            return true;
        }
        if (pool->refcount[existing] < UINT16_MAX) {
            pool->refcount[existing]++;
            block_table[logical_page] = existing;
            pool->refcount[my_phys]--;
            if (pool->refcount[my_phys] == 0u) {
                nc5f_kv_pool_radix_unpublish_phys(pool, my_phys);
                pool->free_stack[pool->free_count++] = my_phys;
            }
            pool->radix_dedup_hits++;
            if (out_deduped) *out_deduped = true;
            return true;
        }
        /* Saturated refcount: keep my_phys unindexed. */
        return true;
    }
    radix_insert_phys(pool, my_phys, hash);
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

uint32_t nc5f_kv_pool_shared_pages(const nc5f_kv_pool *pool)
{
    if (!pool || !pool->refcount) return 0u;
    uint32_t shared = 0u;
    for (uint32_t p = 0u; p < pool->total_pages; ++p) {
        if (pool->refcount[p] > 1u) shared++;
    }
    return shared;
}

uint32_t nc5f_kv_pool_exclusive_pages(const nc5f_kv_pool *pool,
                                      const int32_t      *block_table,
                                      uint32_t            cur_pages)
{
    if (!pool || !pool->refcount || !block_table) return 0u;
    uint32_t excl = 0u;
    for (uint32_t i = 0u; i < cur_pages; ++i) {
        const int32_t phys = block_table[i];
        if (phys >= 0 && (uint32_t)phys < pool->total_pages && pool->refcount[phys] == 1u) {
            excl++;
        }
    }
    return excl;
}

uint32_t nc5f_kv_pool_reclaimable_pages(const nc5f_kv_pool    *pool,
                                        const int32_t *const  *active_bts,
                                        const uint32_t        *active_counts,
                                        uint32_t               n_active)
{
    if (!pool || pool->total_pages == 0u) return 0u;
    if (n_active == 0u || !active_bts || !active_counts) return pool->total_pages;
    uint8_t *pinned = (uint8_t *)calloc(pool->total_pages, 1u);
    if (!pinned) return pool->free_count;
    uint32_t active_unique = 0u;
    for (uint32_t s = 0u; s < n_active; ++s) {
        const int32_t *bt = active_bts[s];
        if (!bt) continue;
        for (uint32_t i = 0u; i < active_counts[s]; ++i) {
            const int32_t phys = bt[i];
            if (phys >= 0 && (uint32_t)phys < pool->total_pages && !pinned[phys]) {
                pinned[phys] = 1u;
                active_unique++;
            }
        }
    }
    free(pinned);
    return (pool->total_pages >= active_unique) ? (pool->total_pages - active_unique) : 0u;
}

bool nc5f_kv_refsim_init(nc5f_kv_refsim *sim, const nc5f_kv_pool *pool)
{
    if (!sim || !pool || pool->total_pages == 0u || !pool->refcount) return false;
    memset(sim, 0, sizeof *sim);
    sim->sim_ref = (uint16_t *)malloc((size_t)pool->total_pages * sizeof(uint16_t));
    if (!sim->sim_ref) return false;
    memcpy(sim->sim_ref, pool->refcount, (size_t)pool->total_pages * sizeof(uint16_t));
    sim->pool = pool;
    sim->sim_free = pool->free_count;
    return true;
}

void nc5f_kv_refsim_free(nc5f_kv_refsim *sim)
{
    if (!sim) return;
    free(sim->sim_ref);
    memset(sim, 0, sizeof *sim);
}

void nc5f_kv_refsim_release_tail(nc5f_kv_refsim *sim,
                                 const int32_t  *block_table,
                                 uint32_t        cur_pages,
                                 uint32_t        keep_pages)
{
    if (!sim || !sim->pool || !sim->sim_ref || !block_table || keep_pages >= cur_pages) return;
    const uint32_t total = sim->pool->total_pages;
    for (uint32_t i = keep_pages; i < cur_pages; ++i) {
        const int32_t phys = block_table[i];
        if (phys >= 0 && (uint32_t)phys < total && sim->sim_ref[phys] > 0u) {
            sim->sim_ref[phys]--;
            if (sim->sim_ref[phys] == 0u) {
                sim->sim_free++;
            }
        }
    }
}

uint32_t nc5f_kv_refsim_count_cow_needed(const nc5f_kv_refsim *sim,
                                         const int32_t *const *bts,
                                         const uint32_t       *cur_pages,
                                         const uint32_t       *lp0s,
                                         const uint32_t       *lp1s,
                                         uint32_t              n_ranges)
{
    if (!sim || !sim->pool || !sim->sim_ref || n_ranges == 0u ||
        !bts || !cur_pages || !lp0s || !lp1s) {
        return 0u;
    }
    const uint32_t total = sim->pool->total_pages;
    uint16_t *touches = (uint16_t *)calloc(total, sizeof(uint16_t));
    if (!touches) {
        /* Conservative OOM fallback: upper bound without deduping multi-touch pages */
        uint32_t upper = 0u;
        for (uint32_t r = 0u; r < n_ranges; ++r) {
            if (!bts[r] || lp0s[r] > lp1s[r]) continue;
            const uint32_t lim = (lp1s[r] < cur_pages[r]) ? lp1s[r] : (cur_pages[r] > 0u ? cur_pages[r] - 1u : 0u);
            if (cur_pages[r] == 0u || lp0s[r] > lim) continue;
            for (uint32_t lp = lp0s[r]; lp <= lim; ++lp) {
                const int32_t phys = bts[r][lp];
                if (phys >= 0 && (uint32_t)phys < total && sim->sim_ref[phys] > 1u) upper++;
            }
        }
        return upper;
    }
    for (uint32_t r = 0u; r < n_ranges; ++r) {
        if (!bts[r] || cur_pages[r] == 0u || lp0s[r] > lp1s[r]) continue;
        const uint32_t lim = (lp1s[r] < cur_pages[r]) ? lp1s[r] : (cur_pages[r] - 1u);
        for (uint32_t lp = lp0s[r]; lp <= lim; ++lp) {
            const int32_t phys = bts[r][lp];
            if (phys >= 0 && (uint32_t)phys < total && touches[phys] < UINT16_MAX) {
                touches[phys]++;
            }
        }
    }
    uint32_t copies = 0u;
    for (uint32_t p = 0u; p < total; ++p) {
        if (touches[p] > 0u && sim->sim_ref[p] > 1u) {
            const uint32_t max_detach = (uint32_t)(sim->sim_ref[p] - 1u);
            copies += ((uint32_t)touches[p] < max_detach) ? (uint32_t)touches[p] : max_detach;
        }
    }
    free(touches);
    return copies;
}

bool nc5f_kv_pool_check_invariants(const nc5f_kv_pool *pool)
{
    if (!pool || pool->total_pages == 0u || !pool->refcount || !pool->free_stack ||
        !pool->has_hash || !pool->page_hash || !pool->radix_slots || pool->radix_cap == 0u) {
        return false;
    }
    if (pool->free_count > pool->total_pages) return false;

    uint8_t *seen_free = (uint8_t *)calloc(pool->total_pages, 1u);
    if (!seen_free) return false;

    bool ok = true;
    for (uint32_t i = 0u; i < pool->free_count; ++i) {
        const int32_t p = pool->free_stack[i];
        if (p < 0 || (uint32_t)p >= pool->total_pages || seen_free[p] ||
            pool->refcount[p] != 0u || pool->has_hash[p]) {
            ok = false;
            break;
        }
        seen_free[p] = 1u;
    }
    if (ok) {
        uint32_t active_unique = 0u;
        uint32_t hashed_pages = 0u;
        for (uint32_t p = 0u; p < pool->total_pages; ++p) {
            if (pool->refcount[p] > 0u) {
                if (seen_free[p]) { ok = false; break; }
                active_unique++;
                if (pool->has_hash[p]) {
                    hashed_pages++;
                    if (nc5f_kv_pool_radix_lookup(pool, &pool->page_hash[p]) != (int32_t)p) {
                        ok = false;
                        break;
                    }
                }
            } else {
                if (!seen_free[p] || pool->has_hash[p]) { ok = false; break; }
            }
        }
        if (active_unique + pool->free_count != pool->total_pages) ok = false;
        if (hashed_pages != pool->radix_entries) ok = false;
    }
    if (ok) {
        uint32_t slot_entries = 0u, slot_tombs = 0u;
        for (uint32_t i = 0u; i < pool->radix_cap; ++i) {
            const int32_t cur = pool->radix_slots[i];
            if (cur == RADIX_EMPTY) continue;
            if (cur == RADIX_TOMBSTONE) { slot_tombs++; continue; }
            if (cur < 0 || (uint32_t)cur >= pool->total_pages ||
                !pool->has_hash[cur] || pool->refcount[cur] == 0u) {
                ok = false;
                break;
            }
            slot_entries++;
        }
        if (slot_entries != pool->radix_entries || slot_tombs != pool->radix_tombstones) {
            ok = false;
        }
    }
    free(seen_free);
    return ok;
}

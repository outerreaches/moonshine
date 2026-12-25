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
    uint8_t bytes[32];
} nc5f_kv_page_hash;

typedef struct {
    uint8_t  sha256[32];  /* SHA-256 of raw encoded image bytes */
    uint32_t start_pos;   /* Prompt token index of first [IMG] token */
    uint32_t n_tokens;    /* Vision embedding token count (excl. [IMG_END]) */
} nc5f_vision_span;

typedef struct {
    uint32_t           total_pages;
    uint32_t           free_count;
    uint16_t          *refcount;         /* [total_pages]: 0 = free, >=1 = active references */
    int32_t           *free_stack;       /* [total_pages]: LIFO stack of free physical page IDs */
    bool              *has_hash;         /* [total_pages]: true if indexed in radix_slots */
    nc5f_kv_page_hash *page_hash;        /* [total_pages]: chained SHA-256 content hash */
    int32_t           *radix_slots;      /* [radix_cap]: -1=empty, -2=tombstone, >=0=phys page */
    uint32_t           radix_cap;        /* Power-of-two capacity >= 2 * total_pages */
    uint32_t           radix_entries;
    uint32_t           radix_tombstones;
    uint64_t           radix_dedup_hits;
    uint64_t           cow_detaches;
} nc5f_kv_pool;

/*
 * Compute chained SHA-256 content hash for full 256-token logical page `page_idx`
 * covering tokens [page_idx*256 .. (page_idx+1)*256), incorporating the parent page hash
 * (NULL for page 0) and any vision spans overlapping this page.
 */
void nc5f_kv_page_compute_hash(const nc5f_kv_page_hash *parent_hash_opt,
                               const uint32_t          *page_tokens_256,
                               uint32_t                 page_idx,
                               const nc5f_vision_span  *spans_opt,
                               size_t                   n_spans,
                               nc5f_kv_page_hash       *out_hash);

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
uint32_t nc5f_kv_pool_shared_pages(const nc5f_kv_pool *pool);

/*
 * Content-addressed Radix CoW KV page directory:
 * - radix_lookup: find an active physical page matching `hash`, or -1 if absent.
 * - radix_publish_or_dedup: called once logical_page has all 256 tokens written.
 *   If another active page already holds `hash`, deduplicates block_table[logical_page]
 *   onto the existing page (incrementing its refcount and freeing the duplicate page!)
 *   and sets *out_deduped = true. Otherwise publishes block_table[logical_page].
 * - radix_unpublish_phys: remove `phys` from the radix index (must be called before
 *   any in-place mutation of an exclusive page).
 */
int32_t nc5f_kv_pool_radix_lookup(const nc5f_kv_pool      *pool,
                                  const nc5f_kv_page_hash *hash);

bool nc5f_kv_pool_radix_publish_or_dedup(nc5f_kv_pool            *pool,
                                         int32_t                 *block_table,
                                         uint32_t                 cur_pages,
                                         uint32_t                 logical_page,
                                         const nc5f_kv_page_hash *hash,
                                         bool                    *out_deduped);

void nc5f_kv_pool_radix_unpublish_phys(nc5f_kv_pool *pool, int32_t phys);

/* Count pages in block_table[0..cur_pages) with refcount == 1 (immediately freed if evicted alone). */
uint32_t nc5f_kv_pool_exclusive_pages(const nc5f_kv_pool *pool,
                                      const int32_t      *block_table,
                                      uint32_t            cur_pages);

/* Exact count of physical pages NOT held by any ACTIVE slot (free + parked-only unique pages). */
uint32_t nc5f_kv_pool_reclaimable_pages(const nc5f_kv_pool    *pool,
                                        const int32_t *const  *active_bts,
                                        const uint32_t        *active_counts,
                                        uint32_t               n_active);

/*
 * Pure-C physical-refcount dry-run simulator for exact shared CoW page eviction planning.
 * Zero mutation to the live nc5f_kv_pool until the caller commits the planned victim list.
 */
typedef struct {
    const nc5f_kv_pool *pool;
    uint16_t           *sim_ref;   /* [pool->total_pages] copy of refcounts */
    uint32_t            sim_free;  /* Simulated free physical pages */
} nc5f_kv_refsim;

bool     nc5f_kv_refsim_init(nc5f_kv_refsim *sim, const nc5f_kv_pool *pool);
void     nc5f_kv_refsim_free(nc5f_kv_refsim *sim);

/* Simulate releasing block_table[keep_pages .. cur_pages): credits sim_free for every
 * physical page whose simulated refcount drops to 0. */
void     nc5f_kv_refsim_release_tail(nc5f_kv_refsim *sim,
                                     const int32_t  *block_table,
                                     uint32_t        cur_pages,
                                     uint32_t        keep_pages);

/* Exact number of CoW copy pages needed across `n_ranges` planned writes (bts[i], lp0s[i]..lp1s[i]
 * inclusive) given current simulated refcounts. Automatically drops to 0 for any page whose last
 * peer has already been released in `sim`. */
uint32_t nc5f_kv_refsim_count_cow_needed(const nc5f_kv_refsim *sim,
                                         const int32_t *const *bts,
                                         const uint32_t       *cur_pages,
                                         const uint32_t       *lp0s,
                                         const uint32_t       *lp1s,
                                         uint32_t              n_ranges);

/* Validate internal consistency (for unit tests and debug assertions). */
bool nc5f_kv_pool_check_invariants(const nc5f_kv_pool *pool);

#ifdef __cplusplus
}
#endif

#endif

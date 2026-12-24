#include "nc5f_kv_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main(void)
{
    /* 1. Token -> page math across boundaries */
    CHECK(nc5f_kv_pages_for_tokens(0u) == 0u, "0 tokens -> 0 pages");
    CHECK(nc5f_kv_pages_for_tokens(1u) == 1u, "1 token -> 1 page");
    CHECK(nc5f_kv_pages_for_tokens(255u) == 1u, "255 tokens -> 1 page");
    CHECK(nc5f_kv_pages_for_tokens(256u) == 1u, "256 tokens -> 1 page");
    CHECK(nc5f_kv_pages_for_tokens(257u) == 2u, "257 tokens -> 2 pages");
    CHECK(nc5f_kv_pages_for_tokens(131072u) == 512u, "128K tokens -> 512 pages");

    /* 2. Init, ascending initial allocation, atomic exhaustion, truncate, release */
    nc5f_kv_pool pool;
    CHECK(nc5f_kv_pool_init(&pool, 16u), "pool init 16");
    CHECK(nc5f_kv_pool_free_pages(&pool) == 16u && nc5f_kv_pool_used_pages(&pool) == 0u, "initial counts");
    CHECK(nc5f_kv_pool_check_invariants(&pool), "initial invariants");

    int32_t bt0[16], bt1[16];
    for (int i = 0; i < 16; ++i) { bt0[i] = -1; bt1[i] = -1; }
    uint32_t n0 = 0u, n1 = 0u;

    CHECK(nc5f_kv_pool_ensure_pages(&pool, bt0, 16u, &n0, 6u), "alloc 6 pages slot0");
    CHECK(n0 == 6u && nc5f_kv_pool_used_pages(&pool) == 6u, "6 used");
    for (int i = 0; i < 6; ++i) CHECK(bt0[i] == i, "deterministic ascending pages");
    CHECK(nc5f_kv_pool_check_invariants(&pool), "invariants after alloc");

    /* Atomic exhaustion: requesting 11 when only 10 free must fail without mutating pool or bt1 */
    CHECK(!nc5f_kv_pool_ensure_pages(&pool, bt1, 16u, &n1, 11u), "exhaustion rejected");
    CHECK(n1 == 0u && bt1[0] == -1 && nc5f_kv_pool_free_pages(&pool) == 10u, "atomic failure preserved state");

    /* Allocate remaining 10 -> pool full */
    CHECK(nc5f_kv_pool_ensure_pages(&pool, bt1, 16u, &n1, 10u), "alloc 10 pages slot1");
    CHECK(nc5f_kv_pool_free_pages(&pool) == 0u && nc5f_kv_pool_check_invariants(&pool), "pool full invariants");

    /* Truncate slot0 from 6 -> 2 frees 4 pages; bt0[2..5] become -1 */
    nc5f_kv_pool_truncate_pages(&pool, bt0, &n0, 2u);
    CHECK(n0 == 2u && nc5f_kv_pool_free_pages(&pool) == 4u, "truncate freed 4");
    for (int i = 2; i < 6; ++i) CHECK(bt0[i] == -1, "truncated entries cleared to -1");
    CHECK(nc5f_kv_pool_check_invariants(&pool), "invariants after truncate");

    /* 3. Copy-on-Write fork + detach + refcount release */
    int32_t bt2[16];
    for (int i = 0; i < 16; ++i) bt2[i] = -1;
    uint32_t n2 = 0u;
    CHECK(nc5f_kv_pool_fork_cow(&pool, bt2, 16u, &n2, bt0, n0), "cow fork slot0 -> slot2");
    CHECK(n2 == 2u && bt2[0] == bt0[0] && bt2[1] == bt0[1], "shared pages");
    CHECK(pool.refcount[bt0[0]] == 2u && pool.refcount[bt0[1]] == 2u, "refcount == 2");
    CHECK(nc5f_kv_pool_free_pages(&pool) == 4u && nc5f_kv_pool_check_invariants(&pool), "cow uses 0 extra pages");

    /* Detach logical page 1 on slot2 -> allocates 1 new page, drops old refcount to 1 */
    int32_t src_p = -1, dst_p = -1;
    const int32_t old_p1 = bt2[1];
    CHECK(nc5f_kv_pool_cow_detach_page(&pool, bt2, n2, 1u, &src_p, &dst_p), "cow detach page 1");
    CHECK(src_p == old_p1 && dst_p != old_p1 && bt2[1] == dst_p, "cow detached to fresh page");
    CHECK(pool.refcount[old_p1] == 1u && pool.refcount[dst_p] == 1u, "refcounts updated");
    CHECK(nc5f_kv_pool_free_pages(&pool) == 3u && nc5f_kv_pool_check_invariants(&pool), "free count decremented by 1");

    /* Detaching an already-unique page is a zero-copy no-op */
    CHECK(nc5f_kv_pool_cow_detach_page(&pool, bt2, n2, 1u, &src_p, &dst_p), "detach unique no-op");
    CHECK(src_p == dst_p && src_p == bt2[1] && nc5f_kv_pool_free_pages(&pool) == 3u, "no page consumed");

    /* Releasing slot0 drops page 0 refcount 2->1 (still held by slot2) and frees old_p1 */
    nc5f_kv_pool_release_all(&pool, bt0, &n0);
    CHECK(n0 == 0u && pool.refcount[bt2[0]] == 1u && pool.refcount[old_p1] == 0u, "slot0 release refcounts");
    CHECK(nc5f_kv_pool_free_pages(&pool) == 4u && nc5f_kv_pool_check_invariants(&pool), "slot0 release invariants");

    nc5f_kv_pool_release_all(&pool, bt1, &n1);
    nc5f_kv_pool_release_all(&pool, bt2, &n2);
    CHECK(nc5f_kv_pool_free_pages(&pool) == 16u && nc5f_kv_pool_used_pages(&pool) == 0u, "all freed");
    CHECK(nc5f_kv_pool_check_invariants(&pool), "clean after full release");

    /* 4. Deterministic free-stack shuffle produces valid non-monotonic permutation */
    nc5f_kv_pool_shuffle_free(&pool, UINT64_C(0x55aa1234deadbeef));
    CHECK(nc5f_kv_pool_check_invariants(&pool), "invariants after shuffle");
    CHECK(nc5f_kv_pool_ensure_pages(&pool, bt0, 16u, &n0, 16u), "alloc all shuffled");
    bool non_monotonic = false;
    uint8_t seen[16] = {0};
    for (int i = 0; i < 16; ++i) {
        CHECK(bt0[i] >= 0 && bt0[i] < 16 && !seen[bt0[i]], "shuffled permutation valid");
        seen[bt0[i]] = 1u;
        if (bt0[i] != i) non_monotonic = true;
    }
    CHECK(non_monotonic, "shuffled order is non-monotonic");
    nc5f_kv_pool_release_all(&pool, bt0, &n0);
    CHECK(nc5f_kv_pool_check_invariants(&pool), "final invariants");

    nc5f_kv_pool_free(&pool);
    printf("test_nc5f_kv_pool: OK\n");
    return 0;
}

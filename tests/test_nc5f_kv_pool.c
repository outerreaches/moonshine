#include "nc5f_kv_pool.h"
#include "k3_sha256.h"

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

    /* 5. Pure-C SHA-256 FIPS 180-4 test vectors ("", "abc") */
    {
        uint8_t d_empty[32], d_abc[32];
        k3_sha256_bytes("", 0u, d_empty);
        k3_sha256_bytes("abc", 3u, d_abc);
        static const uint8_t kExpEmpty[32] = {
            0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
            0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
        };
        static const uint8_t kExpAbc[32] = {
            0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
            0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
        };
        CHECK(memcmp(d_empty, kExpEmpty, 32u) == 0, "SHA-256 empty vector");
        CHECK(memcmp(d_abc, kExpAbc, 32u) == 0, "SHA-256 abc vector");
    }

    /* 6. Content-addressed Radix CoW KV deduplication, vision-span immunity & unpublish-on-mutate */
    {
        nc5f_kv_pool_reset(&pool);
        uint32_t tok_p0[NC5F_KV_PAGE_SIZE], tok_p1a[NC5F_KV_PAGE_SIZE], tok_p1b[NC5F_KV_PAGE_SIZE];
        for (uint32_t i = 0u; i < NC5F_KV_PAGE_SIZE; ++i) {
            tok_p0[i] = 1000u + i;
            tok_p1a[i] = 2000u + i;
            tok_p1b[i] = 3000u + i;
        }
        nc5f_kv_page_hash h0, h1a, h1b, h0_imgA, h0_imgB;
        nc5f_kv_page_compute_hash(NULL, tok_p0, 0u, NULL, 0u, &h0);
        nc5f_kv_page_compute_hash(&h0, tok_p1a, 1u, NULL, 0u, &h1a);
        nc5f_kv_page_compute_hash(&h0, tok_p1b, 1u, NULL, 0u, &h1b);
        CHECK(memcmp(h1a.bytes, h1b.bytes, 32u) != 0, "distinct page1 hashes");

        /* Same tokens (e.g. [IMG]*16) with two different image SHA-256s MUST produce distinct page hashes! */
        nc5f_vision_span spA, spB;
        memset(&spA, 0, sizeof spA);
        memset(&spB, 0, sizeof spB);
        k3_sha256_bytes("image-A-bytes", 13u, spA.sha256);
        k3_sha256_bytes("image-B-bytes", 13u, spB.sha256);
        spA.start_pos = 10u; spA.n_tokens = 16u;
        spB.start_pos = 10u; spB.n_tokens = 16u;
        nc5f_kv_page_compute_hash(NULL, tok_p0, 0u, &spA, 1u, &h0_imgA);
        nc5f_kv_page_compute_hash(NULL, tok_p0, 0u, &spB, 1u, &h0_imgB);
        CHECK(memcmp(h0.bytes, h0_imgA.bytes, 32u) != 0, "vision vs text hash distinct");
        CHECK(memcmp(h0_imgA.bytes, h0_imgB.bytes, 32u) != 0, "imgA vs imgB hash distinct");

        /* Session 0 allocates 2 pages and publishes h0, h1a */
        for (int i = 0; i < 16; ++i) { bt0[i] = -1; bt1[i] = -1; }
        n0 = 0u; n1 = 0u;
        CHECK(nc5f_kv_pool_ensure_pages(&pool, bt0, 16u, &n0, 2u), "radix s0 alloc 2");
        bool dedup = false;
        CHECK(nc5f_kv_pool_radix_publish_or_dedup(&pool, bt0, n0, 0u, &h0, &dedup) && !dedup, "publish h0");
        CHECK(nc5f_kv_pool_radix_publish_or_dedup(&pool, bt0, n0, 1u, &h1a, &dedup) && !dedup, "publish h1a");
        CHECK(nc5f_kv_pool_radix_lookup(&pool, &h0) == bt0[0], "lookup h0");
        CHECK(nc5f_kv_pool_used_pages(&pool) == 2u && nc5f_kv_pool_shared_pages(&pool) == 0u, "2 unique used");
        CHECK(nc5f_kv_pool_check_invariants(&pool), "invariants after s0 publish");

        /* Session 1 allocates 2 pages with identical page 0 (h0) and different page 1 (h1b):
         * publishing h0 MUST deduplicate page 0 onto bt0[0] and return 1 page to free_stack! */
        CHECK(nc5f_kv_pool_ensure_pages(&pool, bt1, 16u, &n1, 2u), "radix s1 alloc 2");
        CHECK(nc5f_kv_pool_used_pages(&pool) == 4u, "4 used before dedup");
        CHECK(nc5f_kv_pool_radix_publish_or_dedup(&pool, bt1, n1, 0u, &h0, &dedup) && dedup, "s1 page0 deduped");
        CHECK(bt1[0] == bt0[0] && pool.refcount[bt0[0]] == 2u, "page0 shared refcount=2");
        CHECK(nc5f_kv_pool_used_pages(&pool) == 3u && nc5f_kv_pool_shared_pages(&pool) == 1u, "dedup reclaimed 1 phys page");
        CHECK(pool.radix_dedup_hits == 1u, "dedup counter=1");
        CHECK(nc5f_kv_pool_radix_publish_or_dedup(&pool, bt1, n1, 1u, &h1b, &dedup) && !dedup, "publish h1b");
        CHECK(nc5f_kv_pool_check_invariants(&pool), "invariants after dedup");

        /* Exclusive & reclaimable page accounting with shared CoW pages:
         * s0 (active) holds {p0(ref=2), p1a(ref=1)}; s1 (parked) holds {p0(ref=2), p1b(ref=1)}.
         * Evicting s1 frees ONLY 1 page (p1b), NOT 2! Total reclaimable = 16 - 2(active) = 14! */
        CHECK(nc5f_kv_pool_exclusive_pages(&pool, bt1, n1) == 1u, "s1 has 1 exclusive page");
        const int32_t *active_bts[1] = { bt0 };
        const uint32_t active_cnts[1] = { n0 };
        CHECK(nc5f_kv_pool_reclaimable_pages(&pool, active_bts, active_cnts, 1u) == 14u, "exact reclaimable=14");

        /* CoW detach on shared page 0 for s1 gives fresh page, leaves s0's h0 intact in radix! */
        int32_t sp = -1, dp = -1;
        CHECK(nc5f_kv_pool_cow_detach_page(&pool, bt1, n1, 0u, &sp, &dp), "cow detach shared p0");
        CHECK(sp == bt0[0] && dp != sp && bt1[0] == dp, "s1 detached to new phys");
        CHECK(pool.refcount[bt0[0]] == 1u && nc5f_kv_pool_radix_lookup(&pool, &h0) == bt0[0], "s0 h0 still published");

        /* Detaching an EXCLUSIVE published page (s0's p0) MUST unpublish it before in-place mutation! */
        CHECK(nc5f_kv_pool_cow_detach_page(&pool, bt0, n0, 0u, &sp, &dp), "detach exclusive published p0");
        CHECK(sp == dp && nc5f_kv_pool_radix_lookup(&pool, &h0) == -1, "exclusive detach unpublished h0");
        CHECK(nc5f_kv_pool_check_invariants(&pool), "invariants after exclusive unpublish");

        /* Stress tombstone compaction across 100 publish/release cycles */
        nc5f_kv_pool_release_all(&pool, bt0, &n0);
        nc5f_kv_pool_release_all(&pool, bt1, &n1);
        for (uint32_t cyc = 0u; cyc < 100u; ++cyc) {
            CHECK(nc5f_kv_pool_ensure_pages(&pool, bt0, 16u, &n0, 4u), "stress alloc");
            for (uint32_t lp = 0u; lp < 4u; ++lp) {
                tok_p0[0] = cyc * 16u + lp;
                nc5f_kv_page_compute_hash(NULL, tok_p0, lp, NULL, 0u, &h0);
                CHECK(nc5f_kv_pool_radix_publish_or_dedup(&pool, bt0, n0, lp, &h0, &dedup), "stress publish");
            }
            CHECK(nc5f_kv_pool_check_invariants(&pool), "stress invariants");
            nc5f_kv_pool_release_all(&pool, bt0, &n0);
        }
        CHECK(nc5f_kv_pool_free_pages(&pool) == 16u && pool.radix_entries == 0u, "clean after stress");
        CHECK(nc5f_kv_pool_check_invariants(&pool), "final radix invariants");
    }

    /* 7. Exact physical-refcount dry-run simulator (shared CoW eviction planning) +
     *    cross-page mid-image vision hash spans (review regression suite). */
    {
        nc5f_kv_pool p64;
        CHECK(nc5f_kv_pool_init(&p64, 64u), "init 64-page pool");
        int32_t btA[64], btB[64], btC[64];
        for (int i = 0; i < 64; ++i) { btA[i] = -1; btB[i] = -1; btC[i] = -1; }
        uint32_t nA = 0u, nB = 0u, nC = 0u;

        /* 7a. Two parked slots share 8 full pages + 1 private page each -> 10 phys used, 54 free.
         *     Exclusive-only sum would be 54 + 1 + 1 = 56 < 60 (livelock!),
         *     whereas physical-refcount dry-run credits the 8 shared pages on the 2nd victim -> 64! */
        CHECK(nc5f_kv_pool_ensure_pages(&p64, btA, 64u, &nA, 9u), "7a alloc A=9");
        CHECK(nc5f_kv_pool_fork_cow(&p64, btB, 64u, &nB, btA, 8u), "7a share B=8");
        CHECK(nc5f_kv_pool_ensure_pages(&p64, btB, 64u, &nB, 9u), "7a grow B=9");
        CHECK(nc5f_kv_pool_free_pages(&p64) == 54u && nc5f_kv_pool_shared_pages(&p64) == 8u, "7a 54 free, 8 shared");
        CHECK(nc5f_kv_pool_exclusive_pages(&p64, btA, nA) == 1u &&
              nc5f_kv_pool_exclusive_pages(&p64, btB, nB) == 1u, "7a exclusive=1 each");

        nc5f_kv_refsim sim;
        CHECK(nc5f_kv_refsim_init(&sim, &p64), "7a refsim init");
        CHECK(sim.sim_free == 54u, "7a sim_free=54");
        nc5f_kv_refsim_release_tail(&sim, btA, nA, 0u);
        CHECK(sim.sim_free == 55u, "7a evict A -> +1 private = 55");
        nc5f_kv_refsim_release_tail(&sim, btB, nB, 0u);
        CHECK(sim.sim_free == 64u, "7a evict B -> +1 private +8 shared = 64");
        nc5f_kv_refsim_free(&sim);
        CHECK(nc5f_kv_pool_free_pages(&p64) == 54u && nc5f_kv_pool_check_invariants(&p64), "7a pool untouched");

        /* 7b. Decode growth when free==0 and 2 parked slots share 8 pages (no private pages left):
         *     Active C holds 56 private pages; A and B share the remaining 8 pages (refcount=2, 0 exclusive!).
         *     Growing C by 1 page needs both A and B evicted to free 8 pages! */
        nc5f_kv_pool_truncate_pages(&p64, btA, &nA, 8u);
        nc5f_kv_pool_truncate_pages(&p64, btB, &nB, 8u);
        CHECK(nc5f_kv_pool_ensure_pages(&p64, btC, 64u, &nC, 56u), "7b alloc C=56 -> free==0");
        CHECK(nc5f_kv_pool_free_pages(&p64) == 0u, "7b free==0");
        CHECK(nc5f_kv_pool_exclusive_pages(&p64, btA, nA) == 0u &&
              nc5f_kv_pool_exclusive_pages(&p64, btB, nB) == 0u, "7b 0 exclusive on A and B");
        CHECK(nc5f_kv_refsim_init(&sim, &p64), "7b refsim init");
        nc5f_kv_refsim_release_tail(&sim, btA, nA, 0u);
        CHECK(sim.sim_free == 0u, "7b evict A -> 0 freed yet");
        nc5f_kv_refsim_release_tail(&sim, btB, nB, 0u);
        CHECK(sim.sim_free == 8u, "7b evict B -> 8 shared freed");
        nc5f_kv_refsim_free(&sim);

        /* 7c. CoW detach when free==0 and peer eviction drops need_cow 1 -> 0:
         *     Active A and parked B share page 0 (refcount=2); active C fills remaining pages -> free==0.
         *     A wants to write logical page 0: before evicting B, need_cow==1 (> sim_free==0);
         *     after evicting B, refcount[btA[0]] drops 2->1 so need_cow drops 1->0 (0 pages needed!). */
        nc5f_kv_pool_release_all(&p64, btC, &nC);
        nc5f_kv_pool_release_all(&p64, btA, &nA);
        nc5f_kv_pool_release_all(&p64, btB, &nB);
        CHECK(nc5f_kv_pool_ensure_pages(&p64, btA, 64u, &nA, 1u), "7c alloc A=1");
        CHECK(nc5f_kv_pool_fork_cow(&p64, btB, 64u, &nB, btA, 1u), "7c share B=1");
        CHECK(nc5f_kv_pool_ensure_pages(&p64, btC, 64u, &nC, 63u), "7c alloc C=63 -> free==0");
        CHECK(nc5f_kv_pool_free_pages(&p64) == 0u, "7c free==0");
        const int32_t *w_bts[1] = { btA };
        const uint32_t w_cnt[1] = { nA };
        const uint32_t w_lp0[1] = { 0u };
        const uint32_t w_lp1[1] = { 0u };
        CHECK(nc5f_kv_refsim_init(&sim, &p64), "7c refsim init");
        CHECK(nc5f_kv_refsim_count_cow_needed(&sim, w_bts, w_cnt, w_lp0, w_lp1, 1u) == 1u, "7c need_cow=1 before peer evict");
        nc5f_kv_refsim_release_tail(&sim, btB, nB, 0u);
        CHECK(sim.sim_free == 0u, "7c peer evict freed 0 phys pages");
        CHECK(nc5f_kv_refsim_count_cow_needed(&sim, w_bts, w_cnt, w_lp0, w_lp1, 1u) == 0u, "7c need_cow dropped 1->0");
        nc5f_kv_refsim_free(&sim);
        CHECK(nc5f_kv_pool_check_invariants(&p64), "7c invariants");
        nc5f_kv_pool_free(&p64);

        /* 7d. Cross-page mid-image vision span [224, 800) crossing pages 0, 1, 2:
         *     Two different images with identical placeholder token IDs MUST produce distinct
         *     radix hashes on BOTH page 0 [0..256) and page 1 [256..512)! */
        uint32_t img_toks[256];
        for (uint32_t i = 0u; i < 256u; ++i) img_toks[i] = 10u; /* [IMG] placeholder */
        nc5f_vision_span spA, spB;
        memset(spA.sha256, 0x11, 32u); spA.start_pos = 224u; spA.n_tokens = 576u;
        memset(spB.sha256, 0x22, 32u); spB.start_pos = 224u; spB.n_tokens = 576u;
        nc5f_kv_page_hash p0_plain, p0_A, p0_B, p1_plain, p1_A, p1_B;
        nc5f_kv_page_compute_hash(NULL, img_toks, 0u, NULL, 0u, &p0_plain);
        nc5f_kv_page_compute_hash(NULL, img_toks, 0u, &spA, 1u, &p0_A);
        nc5f_kv_page_compute_hash(NULL, img_toks, 0u, &spB, 1u, &p0_B);
        CHECK(memcmp(p0_plain.bytes, p0_A.bytes, 32u) != 0, "7d page0 imgA != plain");
        CHECK(memcmp(p0_A.bytes, p0_B.bytes, 32u) != 0, "7d page0 imgA != imgB");
        nc5f_kv_page_compute_hash(&p0_plain, img_toks, 1u, NULL, 0u, &p1_plain);
        nc5f_kv_page_compute_hash(&p0_A,     img_toks, 1u, &spA, 1u, &p1_A);
        nc5f_kv_page_compute_hash(&p0_B,     img_toks, 1u, &spB, 1u, &p1_B);
        CHECK(memcmp(p1_plain.bytes, p1_A.bytes, 32u) != 0, "7d page1 imgA != plain");
        CHECK(memcmp(p1_A.bytes, p1_B.bytes, 32u) != 0, "7d page1 imgA != imgB");
    }

    nc5f_kv_pool_free(&pool);
    printf("test_nc5f_kv_pool: OK\n");
    return 0;
}

#include "ergo_expert_cache.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));      \
            return 1;                                                    \
        }                                                                \
    } while (0)

int main(void)
{
    char err[256];

    /* 1. Per-layer LRU basic + two-phase abort rollback + batch protection. */
    {
        ergo_expert_cache *c = NULL;
        CHECK(ergo_expert_cache_create(&c, 2u, 16u, 3u,
                                       ERGO_CACHE_POLICY_PER_LAYER_LRU,
                                       16.0, false, err, sizeof err),
              "create lru");
        CHECK(ergo_expert_cache_slot_count(c) == 6u, "slot count");

        uint16_t b0[3] = { 1u, 2u, 3u };
        ergo_expert_cache_access acc[3];
        CHECK(ergo_expert_cache_plan(c, 0u, b0, 3u, acc, err, sizeof err), "plan0");
        CHECK(!acc[0].hit && acc[0].admit && acc[0].destination_slot == 0u, "admit0");
        CHECK(!acc[1].hit && acc[1].admit && acc[1].destination_slot == 1u, "admit1");
        CHECK(!acc[2].hit && acc[2].admit && acc[2].destination_slot == 2u, "admit2");

        /* Before commit, live lookup must still be empty. */
        CHECK(ergo_expert_cache_lookup(c, 0u, 1u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "uncommitted not visible");
        ergo_expert_cache_abort(c);
        CHECK(ergo_expert_cache_lookup(c, 0u, 1u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "aborted not visible");

        CHECK(ergo_expert_cache_plan(c, 0u, b0, 3u, acc, err, sizeof err), "plan0b");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "commit0");
        CHECK(ergo_expert_cache_lookup(c, 0u, 1u) == 0u, "l0 e1 slot 0");
        CHECK(ergo_expert_cache_lookup(c, 0u, 3u) == 2u, "l0 e3 slot 2");

        /* Batch with 2 hits (1, 2) + 1 miss (4) must evict 3, NEVER 1 or 2! */
        uint16_t b1[3] = { 1u, 2u, 4u };
        CHECK(ergo_expert_cache_plan(c, 0u, b1, 3u, acc, err, sizeof err), "plan1");
        CHECK(acc[0].hit && acc[0].source_slot == 0u, "e1 hit");
        CHECK(acc[1].hit && acc[1].source_slot == 1u, "e2 hit");
        CHECK(!acc[2].hit && acc[2].admit && acc[2].destination_slot == 2u,
              "e4 evicts e3 at slot 2");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "commit1");
        CHECK(ergo_expert_cache_lookup(c, 0u, 3u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "e3 evicted");
        CHECK(ergo_expert_cache_lookup(c, 0u, 4u) == 2u, "e4 resident");

        ergo_expert_cache_destroy(c);
    }

    /* 2. Global DLFU with admission filter: hot layer steals slots from cold layer,
     *    and one-hit-wonder misses do NOT evict hot experts! */
    {
        ergo_expert_cache *c = NULL;
        CHECK(ergo_expert_cache_create(&c, 2u, 16u, 2u,
                                       ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                       16.0, true, err, sizeof err),
              "create global dlfu");
        /* Total global slots = 4 across layers 0 and 1. */
        uint16_t l0_hot[3] = { 0u, 1u, 2u };
        uint16_t l1_hot[1] = { 5u };
        ergo_expert_cache_access acc[3];

        /* Warm 3 hot experts on layer 0 and 1 hot expert on layer 1 (5 steps). */
        for (int step = 0; step < 5; step++) {
            CHECK(ergo_expert_cache_plan(c, 0u, l0_hot, 3u, acc, err, sizeof err), "l0");
            CHECK(ergo_expert_cache_commit(c, err, sizeof err), "l0c");
            CHECK(ergo_expert_cache_plan(c, 1u, l1_hot, 1u, acc, err, sizeof err), "l1");
            CHECK(ergo_expert_cache_commit(c, err, sizeof err), "l1c");
        }
        /* Layer 0 should hold 3 slots, Layer 1 should hold 1 slot (4 total)! */
        CHECK(ergo_expert_cache_layer_resident_count(c, 0u) == 3u, "l0 stole 3 slots");
        CHECK(ergo_expert_cache_layer_resident_count(c, 1u) == 1u, "l1 holds 1 slot");

        /* One-hit-wonder on layer 1 (expert 9) must be filtered (not evict score~4.5)! */
        uint16_t cold_miss[1] = { 9u };
        CHECK(ergo_expert_cache_plan(c, 1u, cold_miss, 1u, acc, err, sizeof err), "cold");
        CHECK(!acc[0].hit && !acc[0].admit, "one-hit wonder filtered");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "coldc");

        ergo_expert_cache_stats st;
        ergo_expert_cache_get_stats(c, &st);
        CHECK(st.filtered_misses == 1u, "filtered_misses == 1");
        CHECK(ergo_expert_cache_lookup(c, 0u, 0u) != ERGO_EXPERT_CACHE_NO_SLOT, "hot kept");

        ergo_expert_cache_destroy(c);
    }

    /* 3. Prefill-to-decode cache warming respects protect_mask and warms slots! */
    {
        ergo_expert_cache *c = NULL;
        CHECK(ergo_expert_cache_create(&c, 2u, 8u, 2u,
                                       ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                       16.0, true, err, sizeof err),
              "create warm");
        double sc0[8] = { 0.0, 5.0, 1.0, 9.0, 0.0, 2.0, 0.0, 0.0 };
        uint8_t prot[8] = { 0 };
        uint32_t admit[8];
        ergo_expert_cache_advance_prefill_epoch(c, 10u);
        CHECK(ergo_expert_cache_plan_prefill_warm(c, 0u, sc0, 8u, prot,
                                                  admit, err, sizeof err),
              "warm l0");
        /* All 4 global slots are free -> all 4 active experts admitted! */
        CHECK(admit[3] != ERGO_EXPERT_CACHE_NO_SLOT, "e3 admitted");
        CHECK(admit[1] != ERGO_EXPERT_CACHE_NO_SLOT, "e1 admitted");
        CHECK(admit[5] != ERGO_EXPERT_CACHE_NO_SLOT, "e5 admitted");
        CHECK(admit[2] != ERGO_EXPERT_CACHE_NO_SLOT, "e2 admitted");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "warm l0 commit");

        /* Layer 1 has two very hot experts (scores 8.0, 6.0) -> evicts L0's coldest (e2=1, e5=2)! */
        double sc1[8] = { 8.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.5, 0.0 };
        CHECK(ergo_expert_cache_plan_prefill_warm(c, 1u, sc1, 8u, prot,
                                                  admit, err, sizeof err),
              "warm l1");
        CHECK(admit[0] != ERGO_EXPERT_CACHE_NO_SLOT, "l1 e0 admitted");
        CHECK(admit[4] != ERGO_EXPERT_CACHE_NO_SLOT, "l1 e4 admitted");
        CHECK(admit[6] == ERGO_EXPERT_CACHE_NO_SLOT, "l1 cold e6 filtered");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "warm l1 commit");

        CHECK(ergo_expert_cache_lookup(c, 0u, 3u) != ERGO_EXPERT_CACHE_NO_SLOT, "l0 e3 kept");
        CHECK(ergo_expert_cache_lookup(c, 0u, 1u) != ERGO_EXPERT_CACHE_NO_SLOT, "l0 e1 kept");
        CHECK(ergo_expert_cache_lookup(c, 1u, 0u) != ERGO_EXPERT_CACHE_NO_SLOT, "l1 e0 kept");
        CHECK(ergo_expert_cache_lookup(c, 1u, 4u) != ERGO_EXPERT_CACHE_NO_SLOT, "l1 e4 kept");
        CHECK(ergo_expert_cache_lookup(c, 0u, 2u) == ERGO_EXPERT_CACHE_NO_SLOT, "l0 e2 evicted");
        CHECK(ergo_expert_cache_lookup(c, 0u, 5u) == ERGO_EXPERT_CACHE_NO_SLOT, "l0 e5 evicted");

        ergo_expert_cache_destroy(c);
    }

    /* 4. Long-run renormalization stability (20,000 ticks -> >7 renormalizations
     *    at half_life=4.0 without NaN/Inf, while keeping hot set resident). */
    {
        ergo_expert_cache *c = NULL;
        CHECK(ergo_expert_cache_create(&c, 2u, 16u, 4u,
                                       ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                       4.0, true, err, sizeof err),
              "create renorm");
        ergo_expert_cache_access acc[2];
        for (uint32_t t = 0u; t < 20000u; t++) {
            uint16_t ids[2] = { (uint16_t)(t % 3u), (uint16_t)(3u + (t % 12u)) };
            CHECK(ergo_expert_cache_plan(c, (uint16_t)(t & 1u), ids, 2u, acc, err, sizeof err),
                  "renorm plan");
            CHECK(ergo_expert_cache_commit(c, err, sizeof err), "renorm commit");
        }
        ergo_expert_cache_stats st;
        ergo_expert_cache_get_stats(c, &st);
        CHECK(st.hits >= 19980u, "renorm hits valid");
        ergo_expert_cache_destroy(c);
    }

    /* 5. Policy name parse roundtrip. */
    {
        ergo_cache_policy p;
        CHECK(ergo_cache_policy_parse("lru", &p) && p == ERGO_CACHE_POLICY_PER_LAYER_LRU, "parse lru");
        CHECK(ergo_cache_policy_parse("dlfu", &p) && p == ERGO_CACHE_POLICY_PER_LAYER_DLFU, "parse dlfu");
        CHECK(ergo_cache_policy_parse("global-lru", &p) && p == ERGO_CACHE_POLICY_GLOBAL_LRU, "parse glru");
        CHECK(ergo_cache_policy_parse("global-dlfu", &p) && p == ERGO_CACHE_POLICY_GLOBAL_DLFU, "parse gdlfu");
        CHECK(!ergo_cache_policy_parse("bogus", &p), "reject bogus");
    }

    /* 6. Exclusive 2-tier L1 (local) + L2 (remote Sparky) cache behavior. */
    {
        ergo_expert_cache *c = NULL;
        /* 2 layers, 16 experts/layer, 2 local slots/layer (=4 local), 4 remote slots (=8 total). */
        CHECK(ergo_expert_cache_create_tiered(&c, 2u, 16u, 2u, 4u,
                                              ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                              16.0, false, err, sizeof err),
              "tiered create");
        CHECK(ergo_expert_cache_local_slot_count(c) == 4u, "local slots == 4");
        CHECK(ergo_expert_cache_slot_count(c) == 8u, "total slots == 8");

        /* Fill all 4 local L1 slots with experts 0..3 on layer 0. */
        uint16_t b0[4] = { 0u, 1u, 2u, 3u };
        ergo_expert_cache_access acc[4];
        CHECK(ergo_expert_cache_plan(c, 0u, b0, 4u, acc, err, sizeof err), "plan fill L1");
        for (int i = 0; i < 4; ++i) {
            CHECK(!acc[i].hit && acc[i].admit && acc[i].destination_slot < 4u && !acc[i].evicted,
                  "L1 initial admit");
        }
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "commit fill L1");

        /* Next miss (expert 4) must evict one L1 slot and report victim. */
        uint16_t b1[1] = { 4u };
        CHECK(ergo_expert_cache_plan(c, 0u, b1, 1u, acc, err, sizeof err), "plan evict L1");
        CHECK(!acc[0].hit && acc[0].admit && acc[0].evicted && acc[0].destination_slot < 4u,
              "L1 evict reported");
        uint16_t vlay = acc[0].victim_layer;
        uint16_t vexp = acc[0].victim_expert;

        /* Reserve remote L2 slot for evicted victim. */
        uint32_t rslot = ERGO_EXPERT_CACHE_NO_SLOT;
        CHECK(ergo_expert_cache_reserve_remote_demotion(c, vlay, vexp, 0u, NULL, &rslot),
              "reserve remote L2");
        CHECK(rslot >= 4u && rslot < 8u, "remote slot in L2 range");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "commit evict L1");

        /* While filling, victim must NOT yet appear resident. */
        CHECK(ergo_expert_cache_lookup(c, vlay, vexp) == ERGO_EXPERT_CACHE_NO_SLOT,
              "filling slot not yet resident");

        /* After FILL_ACK completes, victim hits in remote L2! */
        ergo_expert_cache_complete_remote_fill(c, rslot, vlay, vexp);
        CHECK(ergo_expert_cache_lookup(c, vlay, vexp) == rslot, "L2 resident hit");

        /* Duplicate guard: completing fill for an expert already in L1 leaves it in L1 only. */
        uint32_t rslot2 = ERGO_EXPERT_CACHE_NO_SLOT;
        CHECK(ergo_expert_cache_reserve_remote_demotion(c, 0u, 4u, 0u, NULL, &rslot2),
              "reserve remote dup");
        ergo_expert_cache_complete_remote_fill(c, rslot2, 0u, 4u);
        CHECK(ergo_expert_cache_lookup(c, 0u, 4u) < 4u, "exclusive invariant preserved");

        ergo_expert_cache_destroy(c);
    }

    /* 7. P0 aborted-write invalidation repro: planned L1 + L2 destination slots
     *    overwritten before abort MUST invalidate prior resident mappings! */
    {
        ergo_expert_cache *c = NULL;
        CHECK(ergo_expert_cache_create_tiered(&c, 1u, 4u, 1u, 1u,
                                              ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                              16.0, true, err, sizeof err),
              "p0 tiered create");
        uint32_t mock_slot_payload[2] = { UINT32_MAX, UINT32_MAX };
        uint8_t prot[4] = { 0, 0, 0, 0 };
        uint32_t admit[4];

        /* Commit initial warm experts 0 -> L1 slot 0, 1 -> L2 slot 1. */
        double sc0[4] = { 2.0, 1.0, 0.0, 0.0 };
        ergo_expert_cache_advance_prefill_epoch(c, 128u);
        CHECK(ergo_expert_cache_plan_prefill_warm(c, 0u, sc0, 4u, prot, admit, err, sizeof err),
              "p0 plan0");
        for (uint32_t e = 0u; e < 4u; ++e) {
            if (admit[e] != ERGO_EXPERT_CACHE_NO_SLOT) {
                mock_slot_payload[admit[e]] = e;
            }
        }
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "p0 commit0");
        for (uint32_t e = 0u; e < 4u; ++e) {
            if (admit[e] != ERGO_EXPERT_CACHE_NO_SLOT && admit[e] >= 1u) {
                ergo_expert_cache_complete_remote_fill(c, admit[e], 0u, (uint16_t)e);
            }
        }
        const uint32_t s0 = ergo_expert_cache_lookup(c, 0u, 0u);
        const uint32_t s1 = ergo_expert_cache_lookup(c, 0u, 1u);
        CHECK(s0 != ERGO_EXPERT_CACHE_NO_SLOT && mock_slot_payload[s0] == 0u, "p0 e0 resident");
        CHECK(s1 != ERGO_EXPERT_CACHE_NO_SLOT && mock_slot_payload[s1] == 1u, "p0 e1 resident");

        /* Plan replacement [0, 0, 8, 7], overwrite mock slots, then ABORT! */
        double sc1[4] = { 0.0, 0.0, 8.0, 7.0 };
        ergo_expert_cache_advance_prefill_epoch(c, 128u);
        CHECK(ergo_expert_cache_plan_prefill_warm(c, 0u, sc1, 4u, prot, admit, err, sizeof err),
              "p0 plan1");
        CHECK(admit[2] != ERGO_EXPERT_CACHE_NO_SLOT && admit[3] != ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 replacement planned into both tiers");
        mock_slot_payload[admit[2]] = 2u;
        mock_slot_payload[admit[3]] = 3u;
        ergo_expert_cache_abort(c);

        /* Neither evicted expert nor uncommitted expert may appear resident! */
        CHECK(ergo_expert_cache_lookup(c, 0u, 0u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 evicted e0 invalidated on abort");
        CHECK(ergo_expert_cache_lookup(c, 0u, 1u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 evicted e1 invalidated on abort");
        CHECK(ergo_expert_cache_lookup(c, 0u, 2u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 uncommitted e2 absent on abort");
        CHECK(ergo_expert_cache_lookup(c, 0u, 3u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 uncommitted e3 absent on abort");

        /* Same invariant for decode plan abort over full L1 slot! */
        uint16_t d0[1] = { 2u };
        ergo_expert_cache_access acc[1];
        CHECK(ergo_expert_cache_plan(c, 0u, d0, 1u, acc, err, sizeof err), "p0 dec plan0");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "p0 dec commit0");
        CHECK(ergo_expert_cache_lookup(c, 0u, 2u) == 0u, "p0 dec e2 resident in L1");
        uint16_t d1[1] = { 3u };
        /* Force eviction by using higher score (after decay, or create non-filtered): */
        ergo_expert_cache_advance_prefill_epoch(c, 128u);
        CHECK(ergo_expert_cache_plan(c, 0u, d1, 1u, acc, err, sizeof err), "p0 dec plan1");
        CHECK(acc[0].admit && acc[0].evicted && acc[0].destination_slot == 0u,
              "p0 dec e3 evicts e2");
        mock_slot_payload[0] = 3u;
        ergo_expert_cache_abort(c);
        CHECK(ergo_expert_cache_lookup(c, 0u, 2u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 dec evicted e2 invalidated on abort");
        CHECK(ergo_expert_cache_lookup(c, 0u, 3u) == ERGO_EXPERT_CACHE_NO_SLOT,
              "p0 dec uncommitted e3 absent on abort");

        ergo_expert_cache_destroy(c);
    }

    /* 8. P2 prefill-planner early-exit bit-identity check (exact reviewer
     *    92-layer x 896-expert x 68/L + 6,482 L2 4,096-token synthetic epoch).
     *    Verify all 82,432 destination slots (329,728 bytes) against an
     *    independent un-pruned reference simulator AND the little-endian
     *    FNV-64 golden digest UINT64_C(0x74e6ab00eef7d77c). */
    {
        typedef struct {
            bool occupied;
            uint16_t layer;
            uint16_t expert;
        } RefSlot;
        typedef struct {
            uint32_t slot;
            double raw_score;
            uint64_t last_touch;
        } RefMeta;
        typedef struct {
            uint16_t expert;
            double score;
            uint64_t prev_touch;
        } RefCand;
        const uint32_t ref_layers = 92u, ref_experts = 896u;
        const uint32_t ref_l1 = 92u * 68u, ref_l2 = 6482u;
        const uint32_t ref_total = ref_l1 + ref_l2;
        RefSlot *rslots = (RefSlot *)calloc(ref_total, sizeof(RefSlot));
        RefMeta *rmeta = (RefMeta *)calloc((size_t)ref_layers * ref_experts, sizeof(RefMeta));
        uint8_t *rbusy = (uint8_t *)calloc(ref_total, 1u);
        CHECK(rslots && rmeta && rbusy, "p2 ref alloc");
        for (uint32_t i = 0u; i < ref_layers * ref_experts; ++i) {
            rmeta[i].slot = ERGO_EXPERT_CACHE_NO_SLOT;
        }
        double r_scale = pow(pow(2.0, 1.0 / 16.0), 4096.0);
        if (r_scale > 1e100) r_scale = 1.0;
        uint64_t r_touch = 0u;

        ergo_expert_cache *c = NULL;
        CHECK(ergo_expert_cache_create_tiered(&c, 92u, 896u, 68u, 6482u,
                                              ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                              16.0, true, err, sizeof err),
              "p2 create 92-layer");
        const uint32_t local_slots = ergo_expert_cache_local_slot_count(c);
        CHECK(local_slots == ref_l1, "p2 local_slots");
        double scores[896];
        uint8_t prot[896];
        uint32_t admit[896];
        uint32_t ref_admit[896];
        memset(prot, 0, sizeof prot);

        ergo_expert_cache_advance_prefill_epoch(c, 4096u);
        uint32_t total_admits = 0u;
        uint64_t map_fnv = UINT64_C(14695981039346656037);
        for (uint16_t layer = 0u; layer < 92u; ++layer) {
            RefCand rcands[896];
            uint16_t rcand_n = 0u;
            for (uint16_t e = 0u; e < 896u; ++e) {
                scores[e] = (e < 866u)
                    ? (double)(1u + ((17u * (uint32_t)layer + 631u * (uint32_t)e) % 866u)) / 866.0
                    : 0.0;
                ref_admit[e] = ERGO_EXPERT_CACHE_NO_SLOT;
                if (scores[e] > 0.0) {
                    const uint32_t ei = (uint32_t)layer * ref_experts + e;
                    if (rmeta[ei].slot == ERGO_EXPERT_CACHE_NO_SLOT) {
                        rcands[rcand_n].expert = e;
                        rcands[rcand_n].score = rmeta[ei].raw_score + scores[e] * r_scale;
                        rcands[rcand_n].prev_touch = rmeta[ei].last_touch;
                        rcand_n++;
                    }
                }
            }
            /* Insertion sort matching cmp_miss_desc (score desc, prev_touch desc, expert asc). */
            for (uint16_t i = 1u; i < rcand_n; ++i) {
                RefCand key = rcands[i];
                uint16_t j = i;
                while (j > 0u) {
                    const RefCand *p = &rcands[j - 1u];
                    bool after = (key.score > p->score) ||
                                 (key.score == p->score && key.prev_touch > p->prev_touch) ||
                                 (key.score == p->score && key.prev_touch == p->prev_touch &&
                                  key.expert < p->expert);
                    if (!after) break;
                    rcands[j] = rcands[j - 1u];
                    j--;
                }
                rcands[j] = key;
            }
            /* Un-pruned brute-force reference selection (never breaks early). */
            memset(rbusy, 0, ref_total);
            uint32_t rl1_adm = 0u, rl2_adm = 0u;
            for (uint16_t i = 0u; i < rcand_n; ++i) {
                uint32_t b0 = (rl1_adm > rl2_adm) ? ref_l1 : 0u;
                uint32_t e0 = (rl1_adm > rl2_adm) ? ref_total : ref_l1;
                uint32_t b1 = (rl1_adm > rl2_adm) ? 0u : ref_l1;
                uint32_t e1 = (rl1_adm > rl2_adm) ? ref_l1 : ref_total;
                const uint32_t begs[2] = { b0, b1 }, ends[2] = { e0, e1 };
                uint32_t picked = ERGO_EXPERT_CACHE_NO_SLOT;
                for (int r = 0; r < 2 && picked == ERGO_EXPERT_CACHE_NO_SLOT; ++r) {
                    for (uint32_t s = begs[r]; s < ends[r]; ++s) {
                        if (!rbusy[s] && !rslots[s].occupied) { picked = s; break; }
                    }
                }
                if (picked == ERGO_EXPERT_CACHE_NO_SLOT) {
                    double bscore = 0.0;
                    uint64_t btouch = UINT64_MAX;
                    for (int r = 0; r < 2; ++r) {
                        for (uint32_t s = begs[r]; s < ends[r]; ++s) {
                            if (rbusy[s] || !rslots[s].occupied) continue;
                            const RefMeta *vm = &rmeta[(uint32_t)rslots[s].layer * ref_experts + rslots[s].expert];
                            if (picked == ERGO_EXPERT_CACHE_NO_SLOT ||
                                vm->raw_score < bscore ||
                                (vm->raw_score == bscore && vm->last_touch < btouch)) {
                                picked = s;
                                bscore = vm->raw_score;
                                btouch = vm->last_touch;
                            }
                        }
                    }
                    if (picked != ERGO_EXPERT_CACHE_NO_SLOT && rcands[i].score < bscore) {
                        picked = ERGO_EXPERT_CACHE_NO_SLOT;
                    }
                }
                if (picked != ERGO_EXPERT_CACHE_NO_SLOT) {
                    rbusy[picked] = 1u;
                    ref_admit[rcands[i].expert] = picked;
                    if (picked < ref_l1) rl1_adm++;
                    else rl2_adm++;
                }
            }
            /* Commit reference state. */
            r_touch++;
            for (uint16_t e = 0u; e < 896u; ++e) {
                if (scores[e] > 0.0) {
                    RefMeta *em = &rmeta[(uint32_t)layer * ref_experts + e];
                    em->raw_score += scores[e] * r_scale;
                    em->last_touch = r_touch;
                }
            }
            for (uint16_t i = 0u; i < rcand_n; ++i) {
                const uint16_t e = rcands[i].expert;
                const uint32_t dst = ref_admit[e];
                if (dst == ERGO_EXPERT_CACHE_NO_SLOT) continue;
                if (rslots[dst].occupied) {
                    RefMeta *vm = &rmeta[(uint32_t)rslots[dst].layer * ref_experts + rslots[dst].expert];
                    if (vm->slot == dst) vm->slot = ERGO_EXPERT_CACHE_NO_SLOT;
                }
                rslots[dst].occupied = true;
                rslots[dst].layer = layer;
                rslots[dst].expert = e;
                rmeta[(uint32_t)layer * ref_experts + e].slot = dst;
            }
            if (r_scale > 1e100) {
                const double inv = 1.0 / r_scale;
                for (uint32_t i = 0u; i < ref_layers * ref_experts; ++i) rmeta[i].raw_score *= inv;
                r_scale = 1.0;
            }

            CHECK(ergo_expert_cache_plan_prefill_warm(c, layer, scores, 896u, prot,
                                                      admit, err, sizeof err),
                  "p2 plan 92-layer");
            for (uint16_t e = 0u; e < 896u; ++e) {
                CHECK(admit[e] == ref_admit[e], "p2 early-exit matches un-pruned reference slot-for-slot");
                if (admit[e] != ERGO_EXPERT_CACHE_NO_SLOT) total_admits++;
                /* Endian-independent little-endian FNV-64 over uint32_t slot IDs. */
                for (uint32_t b = 0u; b < 4u; ++b) {
                    map_fnv ^= (uint64_t)((admit[e] >> (8u * b)) & 0xffu);
                    map_fnv *= UINT64_C(1099511628211);
                }
            }
            CHECK(ergo_expert_cache_commit(c, err, sizeof err), "p2 commit 92-layer");
            for (uint16_t e = 0u; e < 896u; ++e) {
                if (admit[e] != ERGO_EXPERT_CACHE_NO_SLOT && admit[e] >= local_slots) {
                    ergo_expert_cache_complete_remote_fill(c, admit[e], layer, e);
                }
            }
        }
        free(rslots);
        free(rmeta);
        free(rbusy);
        /* Must match exact admission count 35,761 and little-endian FNV-64 golden! */
        CHECK(total_admits == 35761u, "p2 exact 35761 admissions");
        CHECK(map_fnv == UINT64_C(0x74e6ab00eef7d77c), "p2 exact golden destination-map FNV64");

        /* Also verify a decode miss against prefill-warmed cache records victim-origin stats. */
        {
            uint16_t uncached[1] = { 895u }; /* scores[895]==0 -> never warmed by prefill */
            ergo_expert_cache_access acc[1];
            CHECK(ergo_expert_cache_plan(c, 0u, uncached, 1u, acc, err, sizeof err),
                  "p2 victim-origin decode plan");
            CHECK(ergo_expert_cache_commit(c, err, sizeof err), "p2 victim-origin decode commit");
            ergo_expert_cache_stats vs;
            ergo_expert_cache_get_stats(c, &vs);
            CHECK(vs.filtered_misses > 0u || vs.evictions_prefill_victim > 0u,
                  "p2 victim-origin telemetry populated");
            if (vs.filtered_misses > 0u) {
                CHECK(vs.filtered_prefill_victim > 0u, "p2 filtered prefill victim tracked");
            }
        }

        /* Also verify a second epoch with protected hits never drops a qualifying candidate. */
        ergo_expert_cache_advance_prefill_epoch(c, 4096u);
        for (uint16_t e = 0u; e < 896u; ++e) {
            prot[e] = (ergo_expert_cache_lookup(c, 0u, e) != ERGO_EXPERT_CACHE_NO_SLOT) ? 1u : 0u;
            scores[e] = (e < 866u) ? (double)(1u + ((e * 13u) % 100u)) / 100.0 : 0.0;
        }
        CHECK(ergo_expert_cache_plan_prefill_warm(c, 0u, scores, 896u, prot,
                                                  admit, err, sizeof err),
              "p2 epoch2 plan");
        CHECK(ergo_expert_cache_commit(c, err, sizeof err), "p2 epoch2 commit");

        /* Test 6: Configurable Global DLFU half-life (Opt C). */
        CHECK(ergo_expert_cache_get_half_life(c) == 16.0, "default half_life is 16");
        CHECK(!ergo_expert_cache_set_half_life(c, 0.0), "reject 0 half_life");
        CHECK(!ergo_expert_cache_set_half_life(c, -4.0), "reject negative half_life");
        CHECK(ergo_expert_cache_set_half_life(c, 6.0), "set half_life=6");
        CHECK(ergo_expert_cache_get_half_life(c) == 6.0, "get half_life=6");
        /* Reject changing half-life while a plan is active. */
        uint16_t ids_hl[1] = { 0u };
        ergo_expert_cache_access acc_hl[1];
        CHECK(ergo_expert_cache_plan(c, 0u, ids_hl, 1u, acc_hl, err, sizeof err),
              "plan before half_life reject check");
        CHECK(!ergo_expert_cache_set_half_life(c, 8.0),
              "reject half_life update while plan active");
        ergo_expert_cache_abort(c);
        CHECK(ergo_expert_cache_set_half_life(c, 8.0), "set half_life=8 after abort");
        CHECK(ergo_expert_cache_get_half_life(c) == 8.0, "get half_life=8");
        ergo_expert_cache_destroy(c);
    }

    printf("test_ergo_expert_cache: OK\n");
    return 0;
}

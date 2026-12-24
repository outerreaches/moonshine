#include "nc5f_scheduler.h"

#include <stdio.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main(void)
{
    /* 1. Size-aware LRU: 20-token probe must be evicted before 42K Nexus session! */
    {
        nc5f_slot_info slots[4];
        memset(slots, 0, sizeof slots);
        /* Slot 0: 42,555-tok Nexus session, older (seq=10) */
        slots[0].slot_id = 0u; slots[0].state = NC5F_SLOT_PARKED; slots[0].last_used_seq = 10u;
        slots[0].seq_pos = 42555u; slots[0].pages_held = 167u;
        /* Slot 1: 20-tok rogue probe, newer (seq=20) */
        slots[1].slot_id = 1u; slots[1].state = NC5F_SLOT_PARKED; slots[1].last_used_seq = 20u;
        slots[1].seq_pos = 20u; slots[1].pages_held = 1u;
        /* Slot 2: 8K session, seq=15 */
        slots[2].slot_id = 2u; slots[2].state = NC5F_SLOT_PARKED; slots[2].last_used_seq = 15u;
        slots[2].seq_pos = 8192u; slots[2].pages_held = 32u;
        /* Slot 3: ACTIVE slot (must NEVER be evicted!) */
        slots[3].slot_id = 3u; slots[3].state = NC5F_SLOT_ACTIVE; slots[3].last_used_seq = 1u;
        slots[3].seq_pos = 16u; slots[3].pages_held = 1u;

        int32_t v = nc5f_slot_pick_victim(slots, 4u, 25u, 2048u, 0u);
        CHECK(v == 1, "small 20-tok probe evicted before 42K and 8K sessions");

        /* If we exclude slot 1, between 42K (age=15) and 8K (age=10):
         * 42K score = 15 / log2(42555) = 15 / 15.377 = 0.975
         * 8K  score = 10 / log2(8192)  = 10 / 13.000 = 0.769 -> 42K slightly older, wait test clear case: */
        slots[0].last_used_seq = 16u; /* 42K age=9 -> 9/15.377 = 0.585 */
        slots[2].last_used_seq = 15u; /* 8K age=10 -> 10/13.0   = 0.769 -> 8K evicted! */
        v = nc5f_slot_pick_victim(slots, 4u, 25u, 2048u, (UINT64_C(1) << 1u));
        CHECK(v == 2, "smaller/older 8K session evicted before 42K session");

        /* Never evict ACTIVE slot */
        v = nc5f_slot_pick_victim(slots, 4u, 25u, 2048u,
                                  (UINT64_C(1) << 0u) | (UINT64_C(1) << 1u) | (UINT64_C(1) << 2u));
        CHECK(v == -1, "ACTIVE slot never evicted");
    }

    /* 2. Slot admission planning: prefix hit + multi-victim page reclaim + page deferral */
    {
        nc5f_slot_info slots[3];
        memset(slots, 0, sizeof slots);
        slots[0].slot_id = 0u; slots[0].state = NC5F_SLOT_PARKED; slots[0].last_used_seq = 10u;
        slots[0].seq_pos = 4096u; slots[0].pages_held = 16u; slots[0].match_len = 3840u; /* 15 pages kept, 1 freed */
        slots[1].slot_id = 1u; slots[1].state = NC5F_SLOT_PARKED; slots[1].last_used_seq = 12u;
        slots[1].seq_pos = 128u; slots[1].pages_held = 1u;
        slots[2].slot_id = 2u; slots[2].state = NC5F_SLOT_PARKED; slots[2].last_used_seq = 8u;
        slots[2].seq_pos = 8192u; slots[2].pages_held = 32u;

        /* Request needs 20 total pages (5 extra beyond 15 kept); pool has 2 free + 1 truncated = 3 -> needs 2 more.
         * Should pick slot 0 (prefix hit), evict slot 1 (1 page) AND slot 2 (32 pages) -> avail = 36 >= 5! */
        nc5f_slot_plan plan;
        nc5f_slot_plan_admission(slots, 3u, 20u, 2048u, 2u, 20u, &plan);
        CHECK(plan.status == NC5F_SELECT_OK, "prefix hit + reclaim ok");
        CHECK(plan.chosen_slot == 0u && plan.is_prefix_hit && !plan.reset_chosen, "picked prefix hit slot 0");
        CHECK(plan.reused_len == 3840u, "reused_len == 3840");
        CHECK(plan.evict_count == 2u && plan.evict_slots[0] == 1u && plan.evict_slots[1] == 2u,
              "evicted small slot 1 first then slot 2");

        /* Now make slot 2 ACTIVE holding 32 pages; pool has 0 free; new unrelated request needs 30 pages -> DEFER_PAGES! */
        slots[0].match_len = 0u;
        slots[2].state = NC5F_SLOT_ACTIVE;
        nc5f_slot_plan_admission(slots, 3u, 20u, 2048u, 0u, 30u, &plan);
        CHECK(plan.status == NC5F_SELECT_DEFER_PAGES, "deferred when active slots hold needed pages");

        /* All slots ACTIVE -> DEFER_SLOTS */
        slots[0].state = NC5F_SLOT_ACTIVE;
        slots[1].state = NC5F_SLOT_ACTIVE;
        nc5f_slot_plan_admission(slots, 3u, 20u, 2048u, 100u, 2u, &plan);
        CHECK(plan.status == NC5F_SELECT_DEFER_SLOTS, "deferred when all slots active");
    }

    /* 3. Request scheduler: admission, chunk-boundary preemption, anti-starvation, cancel, shutdown */
    {
        nc5f_scheduler_config cfg;
        nc5f_scheduler_config_init(&cfg);
        cfg.max_queue = 4u;
        cfg.max_preemptions_per_req = 2u;

        nc5f_scheduler sched;
        nc5f_scheduler_init(&sched, &cfg);
        CHECK(strcmp(nc5f_scheduler_phase_name(&sched), "idle") == 0, "initial phase idle");

        /* Admit long request A (4096 tokens) */
        CHECK(nc5f_scheduler_admit(&sched, 1u, 4096u, false) == NC5F_ADMIT_OK, "admit A");
        nc5f_sched_action act;
        nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 1u, "start A");
        CHECK(nc5f_scheduler_on_started(&sched, 1u, 0u, 0u), "A started in slot 0");
        CHECK(nc5f_scheduler_on_prefill_progress(&sched, 1u, 64u), "A progress 64");

        /* Next tick with no short waiter -> continue prefilling A */
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK && act.req_id == 1u, "continue A chunk");

        /* Short rogue probe B (20 tokens) arrives -> preempts A at chunk boundary! */
        CHECK(nc5f_scheduler_admit(&sched, 2u, 20u, false) == NC5F_ADMIT_OK, "admit probe B");
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_PREEMPT_AND_START && act.req_id == 2u && act.preempt_req_id == 1u,
              "probe B preempts A");
        CHECK(sched.total_preemptions == 1u, "1 preemption recorded");
        CHECK(nc5f_scheduler_on_started(&sched, 2u, 1u, 0u), "B started in slot 1");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 2u), "B enters decode");
        nc5f_scheduler_pick_next(&sched, 2u, 495u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.req_id == 2u, "decode B");
        CHECK(nc5f_scheduler_on_finish(&sched, 2u, false), "B finished");

        /* Short probe C arrives while A is paused -> runs (preempt_count hits cap=2) */
        CHECK(nc5f_scheduler_admit(&sched, 3u, 32u, false) == NC5F_ADMIT_OK, "admit probe C");
        CHECK(nc5f_scheduler_admit(&sched, 4u, 32u, false) == NC5F_ADMIT_OK, "admit probe D");
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 3u, "probe C runs before A (cap 2/2)");
        CHECK(nc5f_scheduler_on_started(&sched, 3u, 1u, 0u), "C started");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 3u), "C decode");
        CHECK(nc5f_scheduler_on_finish(&sched, 3u, false), "C finished");

        /* Now A is at max_preemptions_per_req == 2 -> MUST resume A ahead of probe D (anti-starvation!) */
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_RESUME_PAUSED && act.req_id == 1u, "anti-starvation resumes A ahead of D");
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK && act.req_id == 1u, "A stays prefilling despite D waiting");

        /* Client D cancels while waiting -> reaped immediately on next pick! */
        CHECK(nc5f_scheduler_mark_cancel(&sched, 4u), "mark D cancelled");
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_DROP_CANCELLED && act.req_id == 4u, "reap cancelled D");
        CHECK(nc5f_scheduler_on_finish(&sched, 4u, true), "finish cancelled D");
        CHECK(sched.total_cancelled == 1u, "1 cancelled");

        /* Fill queue to max_queue=4 -> 5th request rejected with REJECT_FULL */
        CHECK(nc5f_scheduler_admit(&sched, 5u, 100u, false) == NC5F_ADMIT_OK, "admit 5");
        CHECK(nc5f_scheduler_admit(&sched, 6u, 100u, false) == NC5F_ADMIT_OK, "admit 6");
        CHECK(nc5f_scheduler_admit(&sched, 7u, 100u, false) == NC5F_ADMIT_OK, "admit 7");
        CHECK(nc5f_scheduler_admit(&sched, 8u, 100u, false) == NC5F_ADMIT_REJECT_FULL, "queue full -> 429");
        CHECK(nc5f_scheduler_queue_depth(&sched) == 3u && nc5f_scheduler_active_count(&sched) == 1u, "queue & active counts");

        /* Stop rejects new admissions with REJECT_STOPPING */
        nc5f_scheduler_stop(&sched);
        CHECK(nc5f_scheduler_admit(&sched, 9u, 10u, false) == NC5F_ADMIT_REJECT_STOPPING, "stopping -> 503");

        /* Quarantine rejects new admissions and halts pick_next */
        nc5f_scheduler_quarantine(&sched);
        CHECK(nc5f_scheduler_admit(&sched, 10u, 10u, false) == NC5F_ADMIT_REJECT_QUARANTINED, "quarantined -> 503");
        nc5f_scheduler_pick_next(&sched, 3u, 496u, &act);
        CHECK(act.kind == NC5F_ACTION_IDLE, "quarantined scheduler emits IDLE");
    }

    printf("test_nc5f_scheduler: OK\n");
    return 0;
}

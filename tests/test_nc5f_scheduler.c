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

    /* 4. Continuous batching (max_batch = 4): immediate short join, long prefill interleaving, full cap, drop-to-1 */
    {
        nc5f_scheduler_config cfg;
        nc5f_scheduler_config_init(&cfg);
        cfg.max_queue = 8u;
        cfg.max_batch = 4u;
        cfg.decode_per_prefill_chunk = 2u;

        nc5f_scheduler sched;
        nc5f_scheduler_init(&sched, &cfg);

        /* Admit 3 short prompts simultaneously (100 tok each) */
        CHECK(nc5f_scheduler_admit(&sched, 10u, 100u, false) == NC5F_ADMIT_OK, "admit 10");
        CHECK(nc5f_scheduler_admit(&sched, 11u, 100u, false) == NC5F_ADMIT_OK, "admit 11");
        CHECK(nc5f_scheduler_admit(&sched, 12u, 100u, false) == NC5F_ADMIT_OK, "admit 12");

        nc5f_sched_action act;
        /* Req 10 starts & prefills into DECODING */
        nc5f_scheduler_pick_next(&sched, 8u, 512u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 10u, "start 10");
        CHECK(nc5f_scheduler_on_started(&sched, 10u, 0u, 0u), "10 slot 0");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 10u), "10 decoding");

        /* Short Req 11 joins immediately ahead of decoding Req 10 alone */
        nc5f_scheduler_pick_next(&sched, 7u, 500u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 11u, "start short 11");
        CHECK(nc5f_scheduler_on_started(&sched, 11u, 1u, 0u), "11 slot 1");
        nc5f_scheduler_pick_next(&sched, 6u, 490u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK && act.req_id == 11u, "prefill short 11");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 11u), "11 decoding");

        /* Short Req 12 joins immediately too */
        nc5f_scheduler_pick_next(&sched, 6u, 490u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 12u, "start short 12");
        CHECK(nc5f_scheduler_on_started(&sched, 12u, 2u, 0u), "12 slot 2");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 12u), "12 decoding");

        /* All 3 now decode together in ONE B=3 batch! */
        nc5f_scheduler_pick_next(&sched, 5u, 480u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 3u, "batch B=3 decode");
        CHECK(act.batch_req_ids[0] == 10u && act.batch_req_ids[1] == 11u && act.batch_req_ids[2] == 12u, "batch req ids sorted");
        CHECK(act.batch_slot_ids[0] == 0u && act.batch_slot_ids[1] == 1u && act.batch_slot_ids[2] == 2u, "batch slot ids");
        CHECK(nc5f_scheduler_decoding_count(&sched) == 3u, "decoding count 3");

        /* Now a LONG prompt (4096 tok) arrives while B=3 is decoding:
         * decode_per_prefill_chunk=2 -> 2 batched decode steps FIRST, then start & run 1 prefill chunk! */
        CHECK(nc5f_scheduler_admit(&sched, 13u, 4096u, false) == NC5F_ADMIT_OK, "admit long 13");
        nc5f_scheduler_pick_next(&sched, 5u, 480u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 3u, "interleave decode 1/2");
        nc5f_scheduler_pick_next(&sched, 5u, 480u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 3u, "interleave decode 2/2");
        nc5f_scheduler_pick_next(&sched, 5u, 480u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 13u, "start long 13 after 2 decodes");
        CHECK(nc5f_scheduler_on_started(&sched, 13u, 3u, 0u), "13 slot 3");
        nc5f_scheduler_pick_next(&sched, 4u, 464u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK && act.req_id == 13u, "run 1 prefill chunk of long 13");
        CHECK(nc5f_scheduler_on_prefill_progress(&sched, 13u, 64u), "13 progress 64");

        /* Immediately back to 2 B=3 decode steps before next chunk of 13! */
        nc5f_scheduler_pick_next(&sched, 4u, 464u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 3u, "resume B=3 decode 1/2 after chunk");
        nc5f_scheduler_pick_next(&sched, 4u, 464u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 3u, "resume B=3 decode 2/2 after chunk");
        nc5f_scheduler_pick_next(&sched, 4u, 464u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK && act.req_id == 13u, "second chunk of long 13");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 13u), "13 joins decoding");

        /* Now batch is FULL (B=4). Admit 5th request 14 -> must WAIT while B=4 decodes! */
        CHECK(nc5f_scheduler_admit(&sched, 14u, 32u, false) == NC5F_ADMIT_OK, "admit 5th req 14");
        nc5f_scheduler_pick_next(&sched, 4u, 440u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 4u, "full B=4 decode blocks 5th");

        /* Mid-batch cancellation of 11 -> reaped immediately, then 14 joins into B=4! */
        CHECK(nc5f_scheduler_mark_cancel(&sched, 11u), "cancel 11 mid-batch");
        nc5f_scheduler_pick_next(&sched, 4u, 440u, &act);
        CHECK(act.kind == NC5F_ACTION_DROP_CANCELLED && act.req_id == 11u, "reap cancelled 11");
        CHECK(nc5f_scheduler_on_finish(&sched, 11u, true), "finish cancelled 11");

        /* Short waiter 14 now immediately starts & joins B=4! */
        nc5f_scheduler_pick_next(&sched, 5u, 450u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 14u, "14 fills freed batch slot");
        CHECK(nc5f_scheduler_on_started(&sched, 14u, 1u, 0u), "14 slot 1");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 14u), "14 decoding");

        /* Finish 10, 12, 13 -> drop smoothly to B=1 (req 14 alone)! */
        CHECK(nc5f_scheduler_on_finish(&sched, 10u, false), "finish 10");
        CHECK(nc5f_scheduler_on_finish(&sched, 12u, false), "finish 12");
        CHECK(nc5f_scheduler_on_finish(&sched, 13u, false), "finish 13");
        nc5f_scheduler_pick_next(&sched, 7u, 500u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 1u && act.req_id == 14u,
              "seamless drop to B=1");

        /* Update prompt len helper works cleanly */
        CHECK(nc5f_scheduler_admit(&sched, 15u, 2048u, true) == NC5F_ADMIT_OK, "admit vision 15");
        CHECK(nc5f_scheduler_update_prompt_len(&sched, 15u, 6000u), "update vision prompt len");
        /* Oversized updated vision waiter skipped so decoder continues */
        nc5f_scheduler_pick_next(&sched, 7u, 10u, &act);
        CHECK(act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count == 1u && act.req_id == 14u,
              "oversized updated vision waiter skipped so decoder continues");
    }

    /* 5. Two-phase reserve/unreserve/publish + quarantined cancellation reap */
    {
        nc5f_scheduler_config cfg;
        nc5f_scheduler_config_init(&cfg);
        cfg.max_queue = 2u;

        nc5f_scheduler sched;
        nc5f_scheduler_init(&sched, &cfg);

        /* Reserve 2 slots -> 3rd reserve and direct admit reject FULL, yet pick_next stays IDLE. */
        CHECK(nc5f_scheduler_reserve(&sched) == NC5F_ADMIT_OK, "reserve 1");
        CHECK(nc5f_scheduler_reserve(&sched) == NC5F_ADMIT_OK, "reserve 2");
        CHECK(nc5f_scheduler_reserve(&sched) == NC5F_ADMIT_REJECT_FULL, "reserve 3 rejects full");
        CHECK(nc5f_scheduler_admit(&sched, 99u, 32u, false) == NC5F_ADMIT_REJECT_FULL,
              "admit respects reserved_count");
        nc5f_sched_action act;
        nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
        CHECK(act.kind == NC5F_ACTION_IDLE, "reserved entries invisible to pick_next before publish");

        /* Unreserve one, publish the other. */
        nc5f_scheduler_unreserve(&sched);
        CHECK(nc5f_scheduler_publish(&sched, 1u, 64u, false) == NC5F_ADMIT_OK, "publish 1");
        CHECK(sched.reserved_count == 0u, "reserved_count back to 0");
        nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
        CHECK(act.kind == NC5F_ACTION_START_WAITING && act.req_id == 1u, "published req picked");

        /* Reserve another, then quarantine before publish -> publish rejects QUARANTINED and frees reservation. */
        CHECK(nc5f_scheduler_reserve(&sched) == NC5F_ADMIT_OK, "reserve before quarantine");
        nc5f_scheduler_quarantine(&sched);
        CHECK(nc5f_scheduler_publish(&sched, 2u, 64u, false) == NC5F_ADMIT_REJECT_QUARANTINED,
              "publish after quarantine rejected");
        CHECK(sched.reserved_count == 0u, "failed publish still releases reservation");

        /* Uncancelled req 1 emits IDLE while quarantined, but cancelling it reaps DROP_CANCELLED! */
        nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
        CHECK(act.kind == NC5F_ACTION_IDLE, "quarantined uncancelled emits IDLE");
        CHECK(nc5f_scheduler_mark_cancel(&sched, 1u), "mark cancel while quarantined");
        nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
        CHECK(act.kind == NC5F_ACTION_DROP_CANCELLED && act.req_id == 1u,
              "quarantined cancelled entry is reaped");
        CHECK(nc5f_scheduler_on_finish(&sched, 1u, true), "finish quarantined cancelled req");
    }

    /* 6. Unstarted WAITING long job anti-starvation under continuous short arrivals */
    {
        nc5f_scheduler_config cfg;
        nc5f_scheduler_config_init(&cfg);
        cfg.max_queue = 16u;
        cfg.max_batch = 1u;
        cfg.max_preemptions_per_req = 8u;

        nc5f_scheduler sched;
        nc5f_scheduler_init(&sched, &cfg);

        CHECK(nc5f_scheduler_admit(&sched, 1u, 4096u, false) == NC5F_ADMIT_OK, "admit long 1");
        bool long_started = false;
        uint32_t short_started_before_long = 0u;
        uint64_t next_id = 2u;
        for (uint32_t round = 0u; round < 32u && !long_started; ++round) {
            CHECK(nc5f_scheduler_admit(&sched, next_id++, 64u, false) == NC5F_ADMIT_OK, "admit short");
            nc5f_sched_action act;
            nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
            CHECK(act.kind == NC5F_ACTION_START_WAITING, "start waiting req");
            if (act.req_id == 1u) {
                long_started = true;
            } else {
                short_started_before_long++;
                CHECK(nc5f_scheduler_on_started(&sched, act.req_id, 1u, 0u), "short started");
                CHECK(nc5f_scheduler_on_prefill_done(&sched, act.req_id), "short decode");
                CHECK(nc5f_scheduler_on_finish(&sched, act.req_id, false), "short done");
            }
        }
        CHECK(long_started, "unstarted long job was not starved");
        CHECK(short_started_before_long == 8u, "exactly max_preemptions_per_req short bypasses allowed");
        CHECK(sched.total_preemptions == 8u, "8 bypasses accounted in total_preemptions");
    }

    /* 7. Interleaving cadence: 1K and 16K prompts never run consecutive chunks over a live decoder */
    {
        const uint32_t lens[2] = { 1024u, 16384u };
        for (uint32_t li = 0u; li < 2u; ++li) {
            nc5f_scheduler_config cfg;
            nc5f_scheduler_config_init(&cfg);
            cfg.max_batch = 4u;
            cfg.decode_per_prefill_chunk = 4u;

            nc5f_scheduler sched;
            nc5f_scheduler_init(&sched, &cfg);

            /* Start a live decoder (req 1) */
            CHECK(nc5f_scheduler_admit(&sched, 1u, 64u, false) == NC5F_ADMIT_OK, "admit live decoder");
            nc5f_sched_action act;
            nc5f_scheduler_pick_next(&sched, 4u, 512u, &act);
            CHECK(nc5f_scheduler_on_started(&sched, 1u, 0u, 0u), "decoder slot 0");
            CHECK(nc5f_scheduler_on_prefill_done(&sched, 1u), "decoder active");

            /* Admit a 1K or 16K newcomer while req 1 is decoding */
            const uint32_t plen = lens[li];
            CHECK(nc5f_scheduler_admit(&sched, 2u, plen, false) == NC5F_ADMIT_OK, "admit newcomer");

            uint32_t done = 0u;
            uint32_t consec = 0u, max_consec = 0u;
            uint32_t total_chunks = 0u, total_decodes = 0u;
            while (done < plen) {
                nc5f_scheduler_pick_next(&sched, 3u, 512u, &act);
                if (act.kind == NC5F_ACTION_RUN_DECODE) {
                    total_decodes++;
                    consec = 0u;
                } else if (act.kind == NC5F_ACTION_START_WAITING && act.req_id == 2u) {
                    CHECK(nc5f_scheduler_on_started(&sched, 2u, 1u, 0u), "newcomer slot 1");
                } else if (act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK && act.req_id == 2u) {
                    consec++;
                    if (consec > max_consec) max_consec = consec;
                    total_chunks++;
                    done = (done + 64u < plen) ? (done + 64u) : plen;
                    if (done >= plen) CHECK(nc5f_scheduler_on_prefill_done(&sched, 2u), "newcomer done");
                    else CHECK(nc5f_scheduler_on_prefill_progress(&sched, 2u, done), "newcomer progress");
                } else {
                    CHECK(0, "unexpected action in cadence test");
                }
            }
            CHECK(max_consec == 1u, "at most 1 prefill chunk per decode window across entire prompt");
            CHECK(total_decodes == total_chunks * 4u, "exact 4:1 decode-to-chunk interleaving ratio");
        }
    }

    /* 8. Per-waiter worker admission page estimate (active-prefix CoW fork vs unrelated defer) */
    {
        nc5f_scheduler_config cfg;
        nc5f_scheduler_config_init(&cfg);
        cfg.max_batch = 2u;
        cfg.decode_per_prefill_chunk = 4u;

        nc5f_scheduler sched;
        nc5f_scheduler_init(&sched, &cfg);

        /* Active slot 0 decodes 8,192 tokens (32/64 pages used -> 32 reclaimable pages, 1 slot free). */
        CHECK(nc5f_scheduler_admit(&sched, 1u, 8192u, false) == NC5F_ADMIT_OK, "admit active 1");
        nc5f_sched_action act;
        nc5f_scheduler_pick_next(&sched, 2u, 64u, &act);
        CHECK(nc5f_scheduler_on_started(&sched, 1u, 0u, 0u), "active 1 started");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 1u), "active 1 decoding");

        /* Unrelated 8,256-tok waiter (33 pages > 32 reclaimable) MUST remain deferred without spinning. */
        CHECK(nc5f_scheduler_admit(&sched, 2u, 8256u, false) == NC5F_ADMIT_OK, "admit unrelated 2");
        for (uint32_t i = 0u; i < 12u; ++i) {
            nc5f_scheduler_pick_next(&sched, 1u, 32u, &act);
            CHECK(act.kind == NC5F_ACTION_RUN_DECODE, "unrelated 33p waiter stays deferred");
        }

        /* Matching 8,256-tok continuation shares 32 pages with active slot 0 -> worker estimates 1 page! */
        CHECK(nc5f_scheduler_admit(&sched, 3u, 8256u, false) == NC5F_ADMIT_OK, "admit forkable 3");
        CHECK(nc5f_scheduler_set_admit_pages(&sched, 3u, 1u), "set_admit_pages(3, 1)");
        CHECK(nc5f_scheduler_set_admit_pages(&sched, 2u, UINT32_MAX), "mark unrelated 2 infeasible");
        uint32_t start_round = 0u;
        for (uint32_t i = 1u; i <= 12u; ++i) {
            nc5f_scheduler_pick_next(&sched, 1u, 32u, &act);
            if (act.kind == NC5F_ACTION_START_WAITING) {
                CHECK(act.req_id == 3u, "picked forkable waiter 3, not unrelated 2");
                start_round = i;
                break;
            }
            CHECK(act.kind == NC5F_ACTION_RUN_DECODE, "decode before interleaved start");
        }
        CHECK(start_round == 5u, "forkable continuation admitted on round 5 (matching 4:1 cadence)");

        /* Updating prompt_len resets admit_pages to conservative ceil(prompt_len / 256). */
        CHECK(nc5f_scheduler_update_prompt_len(&sched, 2u, 256u), "update_prompt_len resets admit_pages");
        CHECK(nc5f_scheduler_on_started(&sched, 3u, 1u, 8192u), "started 3");
        CHECK(nc5f_scheduler_on_prefill_done(&sched, 3u), "3 decoding");
    }

    printf("test_nc5f_scheduler: OK\n");
    return 0;
}

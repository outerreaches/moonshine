#ifndef NC5F_SCHEDULER_H
#define NC5F_SCHEDULER_H

#include "nc5f_kv_pool.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Pure-C multi-slot admission, size-aware LRU victim selection, and chunk-boundary
 * preemption scheduler for Moonshine's Mistral 5 server (and reusable across lanes).
 */
#define NC5F_SCHED_MAX_SLOTS 64u
#define NC5F_SCHED_MAX_QUEUE 64u
#define NC5F_SCHED_MAX_BATCH 4u

typedef enum {
    NC5F_SLOT_EMPTY = 0,
    NC5F_SLOT_PARKED,
    NC5F_SLOT_ACTIVE,
} nc5f_slot_state;

typedef struct {
    uint32_t        slot_id;
    nc5f_slot_state state;
    uint64_t        last_used_seq;
    uint32_t        seq_pos;
    uint32_t        pages_held;
    uint32_t        match_len;  /* Strict prefix match < prompt_len (populated by caller) */
    bool            has_vision;
} nc5f_slot_info;

typedef enum {
    NC5F_SELECT_OK = 0,
    NC5F_SELECT_DEFER_SLOTS,
    NC5F_SELECT_DEFER_PAGES,
} nc5f_select_status;

typedef struct {
    nc5f_select_status status;
    uint32_t           chosen_slot;
    bool               is_prefix_hit;
    bool               reset_chosen;   /* true if chosen slot was a PARKED victim to clear */
    uint32_t           reused_len;
    uint32_t           evict_slots[NC5F_SCHED_MAX_SLOTS];
    uint32_t           evict_count;
} nc5f_slot_plan;

/*
 * Pick the lowest-priority PARKED slot to evict.
 * Never evicts EMPTY or ACTIVE slots, nor slots masked in exclude_mask (bit i = slot i).
 * Two-tier size-aware policy:
 *   1. Prefer evicting small probes (seq_pos < protect_min_tokens), oldest first.
 *   2. Otherwise maximize weighted_age = (now_seq - last_used_seq) / log2(max(seq_pos, 16)).
 * Returns slot index in [0..n_slots-1], or -1 if no eligible PARKED slot exists.
 */
int32_t nc5f_slot_pick_victim(const nc5f_slot_info *slots,
                              uint32_t              n_slots,
                              uint64_t              now_seq,
                              uint32_t              protect_min_tokens,
                              uint64_t              exclude_mask);

/*
 * Plan slot assignment + any PARKED victim evictions required to admit a prompt needing
 * need_total_pages physical KV pages (typically nc5f_kv_pages_for_tokens(prompt_len)).
 */
void nc5f_slot_plan_admission(const nc5f_slot_info *slots,
                              uint32_t              n_slots,
                              uint64_t              now_seq,
                              uint32_t              protect_min_tokens,
                              uint32_t              pool_free_pages,
                              uint32_t              need_total_pages,
                              nc5f_slot_plan       *out_plan);

/* ---------------- Request Queue & Chunk-Boundary Preemption ---------------- */

typedef enum {
    NC5F_REQ_FREE = 0,
    NC5F_REQ_WAITING,
    NC5F_REQ_PREFILLING,
    NC5F_REQ_PAUSED,
    NC5F_REQ_DECODING,
} nc5f_req_state;

typedef enum {
    NC5F_ADMIT_OK = 0,
    NC5F_ADMIT_REJECT_FULL,
    NC5F_ADMIT_REJECT_STOPPING,
    NC5F_ADMIT_REJECT_QUARANTINED,
} nc5f_admit_result;

typedef enum {
    NC5F_ACTION_IDLE = 0,
    NC5F_ACTION_DROP_CANCELLED,     /* Cancel/cleanup req_id (was waiting or paused) */
    NC5F_ACTION_RUN_DECODE,         /* Advance active decoding request req_id */
    NC5F_ACTION_RUN_PREFILL_CHUNK,  /* Advance active prefilling request req_id by 1 chunk */
    NC5F_ACTION_PREEMPT_AND_START,  /* Pause preempt_req_id, start short waiting req_id */
    NC5F_ACTION_START_WAITING,      /* Assign slot & start waiting req_id */
    NC5F_ACTION_RESUME_PAUSED,      /* Resume paused prefill req_id */
} nc5f_sched_action_kind;

typedef struct {
    nc5f_sched_action_kind kind;
    uint64_t               req_id;
    uint64_t               preempt_req_id; /* Valid for NC5F_ACTION_PREEMPT_AND_START */
    uint32_t               slot_id;        /* Assigned slot if already bound */
    uint32_t               batch_count;    /* Valid for NC5F_ACTION_RUN_DECODE (1..NC5F_SCHED_MAX_BATCH) */
    uint64_t               batch_req_ids[NC5F_SCHED_MAX_BATCH];
    uint32_t               batch_slot_ids[NC5F_SCHED_MAX_BATCH];
} nc5f_sched_action;

typedef struct {
    uint32_t max_queue;                /* Default 16, cap NC5F_SCHED_MAX_QUEUE */
    uint32_t max_batch;                /* Default 1, cap NC5F_SCHED_MAX_BATCH (4) */
    uint32_t decode_per_prefill_chunk; /* Interleave N decode steps per long prefill chunk when max_batch>1 (default 4) */
    uint32_t fast_join_max_tokens;     /* Only prompts <= this bypass decode interleaving when joining a batch (default 128) */
    bool     preempt_enabled;          /* Default true */
    uint32_t preempt_min_rem_tokens;   /* Default 512 */
    uint32_t preempt_max_short_tokens; /* Default 1024 */
    uint32_t max_preemptions_per_req;  /* Default 8 */
} nc5f_scheduler_config;

typedef struct {
    bool           in_use;
    uint64_t       req_id;
    uint64_t       admit_seq;
    nc5f_req_state state;
    uint32_t       prompt_len;
    uint32_t       admit_pages; /* Required physical pages (default ceil(prompt_len/256), updated by worker estimate) */
    uint32_t       done_tokens;
    uint32_t       slot_id;
    bool           has_slot;
    bool           has_vision;
    bool           cancel_requested;
    uint32_t       preempt_count;
} nc5f_sched_req;

typedef struct {
    nc5f_scheduler_config cfg;
    nc5f_sched_req        reqs[NC5F_SCHED_MAX_QUEUE];
    uint64_t              next_admit_seq;
    uint32_t              reserved_count;
    uint32_t              decodes_since_prefill;
    bool                  stopping;
    bool                  quarantined;
    uint64_t              total_preemptions;
    uint64_t              total_completed;
    uint64_t              total_cancelled;
} nc5f_scheduler;

void nc5f_scheduler_config_init(nc5f_scheduler_config *cfg);
void nc5f_scheduler_init(nc5f_scheduler *sched, const nc5f_scheduler_config *cfg);

/* Two-phase admission for intake threads that do unlocked socket I/O (e.g. SSE headers):
 * 1. reserve() checks capacity/state without exposing an entry to pick_next().
 * 2. On I/O failure call unreserve(); on success call publish() under the same lock
 *    that enqueues the request payload into the worker's incoming queue. */
nc5f_admit_result nc5f_scheduler_reserve(nc5f_scheduler *sched);
void              nc5f_scheduler_unreserve(nc5f_scheduler *sched);
nc5f_admit_result nc5f_scheduler_publish(nc5f_scheduler *sched,
                                         uint64_t        req_id,
                                         uint32_t        prompt_len,
                                         bool            has_vision);

nc5f_admit_result nc5f_scheduler_admit(nc5f_scheduler *sched,
                                       uint64_t        req_id,
                                       uint32_t        prompt_len,
                                       bool            has_vision);

bool nc5f_scheduler_mark_cancel(nc5f_scheduler *sched, uint64_t req_id);
void nc5f_scheduler_stop(nc5f_scheduler *sched);
void nc5f_scheduler_quarantine(nc5f_scheduler *sched);

/*
 * Decide the next execution step for the single-GPU worker loop.
 * - reclaimable_slots: number of EMPTY + PARKED slots available for starting a new request.
 * - reclaimable_pages: free_pages + sum(pages_held of all PARKED slots) available for a new request.
 */
void nc5f_scheduler_pick_next(nc5f_scheduler    *sched,
                              uint32_t           reclaimable_slots,
                              uint32_t           reclaimable_pages,
                              nc5f_sched_action *out_action);

bool nc5f_scheduler_on_started(nc5f_scheduler *sched, uint64_t req_id, uint32_t slot_id, uint32_t reused_len);
bool nc5f_scheduler_update_prompt_len(nc5f_scheduler *sched, uint64_t req_id, uint32_t prompt_len);
bool nc5f_scheduler_set_admit_pages(nc5f_scheduler *sched, uint64_t req_id, uint32_t admit_pages);
bool nc5f_scheduler_on_prefill_progress(nc5f_scheduler *sched, uint64_t req_id, uint32_t done_tokens);
bool nc5f_scheduler_on_prefill_done(nc5f_scheduler *sched, uint64_t req_id);
bool nc5f_scheduler_on_finish(nc5f_scheduler *sched, uint64_t req_id, bool cancelled);

uint32_t nc5f_scheduler_queue_depth(const nc5f_scheduler *sched);
uint32_t nc5f_scheduler_active_count(const nc5f_scheduler *sched);
uint32_t nc5f_scheduler_decoding_count(const nc5f_scheduler *sched);
const char *nc5f_scheduler_phase_name(const nc5f_scheduler *sched);

#ifdef __cplusplus
}
#endif

#endif

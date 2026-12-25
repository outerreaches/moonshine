#include "nc5f_scheduler.h"

#include <math.h>
#include <string.h>

int32_t nc5f_slot_pick_victim(const nc5f_slot_info *slots,
                              uint32_t              n_slots,
                              uint64_t              now_seq,
                              uint32_t              protect_min_tokens,
                              uint64_t              exclude_mask)
{
    if (!slots || n_slots == 0u) return -1;
    if (n_slots > NC5F_SCHED_MAX_SLOTS) n_slots = NC5F_SCHED_MAX_SLOTS;

    /* Tier 1: Prefer evicting small probes (seq_pos < protect_min_tokens), oldest first. */
    int32_t best_small = -1;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if ((exclude_mask & (UINT64_C(1) << i)) != 0u) continue;
        if (slots[i].state != NC5F_SLOT_PARKED) continue;
        if (slots[i].seq_pos >= protect_min_tokens) continue;
        if (best_small < 0 ||
            slots[i].last_used_seq < slots[best_small].last_used_seq ||
            (slots[i].last_used_seq == slots[best_small].last_used_seq &&
             slots[i].seq_pos < slots[best_small].seq_pos)) {
            best_small = (int32_t)i;
        }
    }
    if (best_small >= 0) return best_small;

    /* Tier 2: All parked slots are large sessions -> score by age / log2(max(seq_pos, 16)). */
    int32_t best_large = -1;
    double best_score = -1.0;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if ((exclude_mask & (UINT64_C(1) << i)) != 0u) continue;
        if (slots[i].state != NC5F_SLOT_PARKED) continue;
        const double age = (now_seq > slots[i].last_used_seq)
            ? (double)(now_seq - slots[i].last_used_seq)
            : 1.0;
        const double sz = (slots[i].seq_pos > 16u) ? (double)slots[i].seq_pos : 16.0;
        const double score = age / log2(sz);
        if (best_large < 0 ||
            score > best_score + 1e-12 ||
            (fabs(score - best_score) <= 1e-12 &&
             slots[i].last_used_seq < slots[best_large].last_used_seq)) {
            best_large = (int32_t)i;
            best_score = score;
        }
    }
    return best_large;
}

void nc5f_slot_plan_admission(const nc5f_slot_info *slots,
                              uint32_t              n_slots,
                              uint64_t              now_seq,
                              uint32_t              protect_min_tokens,
                              uint32_t              pool_free_pages,
                              uint32_t              need_total_pages,
                              nc5f_slot_plan       *out_plan)
{
    if (!out_plan) return;
    memset(out_plan, 0, sizeof *out_plan);
    out_plan->status = NC5F_SELECT_DEFER_SLOTS;
    if (!slots || n_slots == 0u) return;
    if (n_slots > NC5F_SCHED_MAX_SLOTS) n_slots = NC5F_SCHED_MAX_SLOTS;

    /* 1. Longest strict prefix match across PARKED slots. */
    int32_t best_match = -1;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (slots[i].state != NC5F_SLOT_PARKED) continue;
        if (slots[i].match_len == 0u) continue;
        if (best_match < 0 ||
            slots[i].match_len > slots[best_match].match_len ||
            (slots[i].match_len == slots[best_match].match_len &&
             slots[i].last_used_seq > slots[best_match].last_used_seq)) {
            best_match = (int32_t)i;
        }
    }

    int32_t chosen = -1;
    bool is_hit = false;
    bool reset_chosen = false;
    uint32_t reused_len = 0u;
    uint32_t kept_pages = 0u;
    uint32_t avail_pages = pool_free_pages;

    if (best_match >= 0) {
        chosen = best_match;
        is_hit = true;
        reused_len = slots[chosen].match_len;
        kept_pages = nc5f_kv_pages_for_tokens(reused_len);
        /* Truncating tail pages beyond reused_len returns excess pages immediately. */
        if (slots[chosen].pages_held > kept_pages) {
            avail_pages += (slots[chosen].pages_held - kept_pages);
        }
    } else {
        /* 2. Prefer an EMPTY slot. */
        for (uint32_t i = 0u; i < n_slots; ++i) {
            if (slots[i].state == NC5F_SLOT_EMPTY) {
                chosen = (int32_t)i;
                break;
            }
        }
        /* 3. Otherwise evict lowest-priority PARKED victim. */
        if (chosen < 0) {
            chosen = nc5f_slot_pick_victim(slots, n_slots, now_seq, protect_min_tokens, 0u);
            if (chosen < 0) {
                out_plan->status = NC5F_SELECT_DEFER_SLOTS;
                return;
            }
            reset_chosen = true;
            avail_pages += slots[chosen].pages_held;
        }
    }

    const uint32_t extra_needed = (need_total_pages > kept_pages) ? (need_total_pages - kept_pages) : 0u;
    uint64_t exclude_mask = UINT64_C(1) << (uint32_t)chosen;
    uint32_t evict_n = 0u;

    while (avail_pages < extra_needed) {
        const int32_t vic = nc5f_slot_pick_victim(slots, n_slots, now_seq, protect_min_tokens, exclude_mask);
        if (vic < 0) {
            out_plan->status = NC5F_SELECT_DEFER_PAGES;
            return;
        }
        exclude_mask |= (UINT64_C(1) << (uint32_t)vic);
        out_plan->evict_slots[evict_n++] = (uint32_t)vic;
        avail_pages += slots[vic].pages_held;
    }

    out_plan->status = NC5F_SELECT_OK;
    out_plan->chosen_slot = (uint32_t)chosen;
    out_plan->is_prefix_hit = is_hit;
    out_plan->reset_chosen = reset_chosen;
    out_plan->reused_len = reused_len;
    out_plan->evict_count = evict_n;
}

/* ---------------- Request Queue & Chunk-Boundary Preemption ---------------- */

void nc5f_scheduler_config_init(nc5f_scheduler_config *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->max_queue = 16u;
    cfg->max_batch = 1u;
    cfg->decode_per_prefill_chunk = 4u;
    cfg->fast_join_max_tokens = 128u;
    cfg->preempt_enabled = true;
    cfg->preempt_min_rem_tokens = 512u;
    cfg->preempt_max_short_tokens = 1024u;
    cfg->max_preemptions_per_req = 8u;
}

void nc5f_scheduler_init(nc5f_scheduler *sched, const nc5f_scheduler_config *cfg)
{
    if (!sched) return;
    memset(sched, 0, sizeof *sched);
    if (cfg) sched->cfg = *cfg;
    else nc5f_scheduler_config_init(&sched->cfg);
    if (sched->cfg.max_queue == 0u) sched->cfg.max_queue = 16u;
    if (sched->cfg.max_queue > NC5F_SCHED_MAX_QUEUE) sched->cfg.max_queue = NC5F_SCHED_MAX_QUEUE;
    if (sched->cfg.max_batch == 0u) sched->cfg.max_batch = 1u;
    if (sched->cfg.max_batch > NC5F_SCHED_MAX_BATCH) sched->cfg.max_batch = NC5F_SCHED_MAX_BATCH;
    sched->next_admit_seq = 1u;
}

static nc5f_sched_req *find_req(nc5f_scheduler *sched, uint64_t req_id)
{
    if (!sched) return NULL;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (sched->reqs[i].in_use && sched->reqs[i].req_id == req_id) {
            return &sched->reqs[i];
        }
    }
    return NULL;
}

static uint32_t count_in_use(const nc5f_scheduler *sched)
{
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (sched->reqs[i].in_use) n++;
    }
    return n;
}

static nc5f_admit_result insert_waiting_entry(nc5f_scheduler *sched,
                                              uint64_t        req_id,
                                              uint32_t        prompt_len,
                                              bool            has_vision)
{
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (!sched->reqs[i].in_use) {
            nc5f_sched_req *r = &sched->reqs[i];
            memset(r, 0, sizeof *r);
            r->in_use = true;
            r->req_id = req_id;
            r->admit_seq = sched->next_admit_seq++;
            r->state = NC5F_REQ_WAITING;
            r->prompt_len = prompt_len;
            r->admit_pages = nc5f_kv_pages_for_tokens(prompt_len);
            r->has_vision = has_vision;
            return NC5F_ADMIT_OK;
        }
    }
    return NC5F_ADMIT_REJECT_FULL;
}

nc5f_admit_result nc5f_scheduler_reserve(nc5f_scheduler *sched)
{
    if (!sched) return NC5F_ADMIT_REJECT_QUARANTINED;
    if (sched->quarantined) return NC5F_ADMIT_REJECT_QUARANTINED;
    if (sched->stopping) return NC5F_ADMIT_REJECT_STOPPING;
    if (count_in_use(sched) + sched->reserved_count >= sched->cfg.max_queue) {
        return NC5F_ADMIT_REJECT_FULL;
    }
    sched->reserved_count++;
    return NC5F_ADMIT_OK;
}

void nc5f_scheduler_unreserve(nc5f_scheduler *sched)
{
    if (sched && sched->reserved_count > 0u) {
        sched->reserved_count--;
    }
}

nc5f_admit_result nc5f_scheduler_publish(nc5f_scheduler *sched,
                                         uint64_t        req_id,
                                         uint32_t        prompt_len,
                                         bool            has_vision)
{
    if (!sched) return NC5F_ADMIT_REJECT_QUARANTINED;
    if (sched->reserved_count > 0u) sched->reserved_count--;
    if (sched->quarantined) return NC5F_ADMIT_REJECT_QUARANTINED;
    if (sched->stopping) return NC5F_ADMIT_REJECT_STOPPING;
    return insert_waiting_entry(sched, req_id, prompt_len, has_vision);
}

nc5f_admit_result nc5f_scheduler_admit(nc5f_scheduler *sched,
                                       uint64_t        req_id,
                                       uint32_t        prompt_len,
                                       bool            has_vision)
{
    if (!sched) return NC5F_ADMIT_REJECT_QUARANTINED;
    if (sched->quarantined) return NC5F_ADMIT_REJECT_QUARANTINED;
    if (sched->stopping) return NC5F_ADMIT_REJECT_STOPPING;
    if (count_in_use(sched) + sched->reserved_count >= sched->cfg.max_queue) {
        return NC5F_ADMIT_REJECT_FULL;
    }
    return insert_waiting_entry(sched, req_id, prompt_len, has_vision);
}

bool nc5f_scheduler_mark_cancel(nc5f_scheduler *sched, uint64_t req_id)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r) return false;
    r->cancel_requested = true;
    return true;
}

void nc5f_scheduler_stop(nc5f_scheduler *sched)
{
    if (sched) sched->stopping = true;
}

void nc5f_scheduler_quarantine(nc5f_scheduler *sched)
{
    if (sched) sched->quarantined = true;
}

static nc5f_sched_req *find_waiting_fifo(nc5f_scheduler *sched,
                                         bool            short_only,
                                         uint32_t        reclaimable_slots,
                                         uint32_t        reclaimable_pages)
{
    if (reclaimable_slots == 0u) return NULL;
    nc5f_sched_req *best = NULL;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        nc5f_sched_req *r = &sched->reqs[i];
        if (!r->in_use || r->state != NC5F_REQ_WAITING || r->cancel_requested) continue;
        if (short_only && r->prompt_len > sched->cfg.preempt_max_short_tokens) continue;
        if (r->admit_pages > reclaimable_pages) continue;
        if (!best || r->admit_seq < best->admit_seq) best = r;
    }
    return best;
}

static void emit_decode_batch(nc5f_sched_req   **dec,
                              uint32_t           n_dec,
                              nc5f_sched_action *out_action)
{
    out_action->kind = NC5F_ACTION_RUN_DECODE;
    out_action->batch_count = n_dec;
    out_action->req_id = dec[0]->req_id;
    out_action->slot_id = dec[0]->slot_id;
    for (uint32_t i = 0u; i < n_dec; ++i) {
        out_action->batch_req_ids[i] = dec[i]->req_id;
        out_action->batch_slot_ids[i] = dec[i]->slot_id;
    }
}

void nc5f_scheduler_pick_next(nc5f_scheduler    *sched,
                              uint32_t           reclaimable_slots,
                              uint32_t           reclaimable_pages,
                              nc5f_sched_action *out_action)
{
    if (!out_action) return;
    memset(out_action, 0, sizeof *out_action);
    out_action->kind = NC5F_ACTION_IDLE;
    if (!sched) return;

    /* 0. Reap any cancelled request immediately (even while quarantined so peers/slots clean up!). */
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        nc5f_sched_req *r = &sched->reqs[i];
        if (r->in_use && r->cancel_requested) {
            out_action->kind = NC5F_ACTION_DROP_CANCELLED;
            out_action->req_id = r->req_id;
            out_action->slot_id = r->slot_id;
            return;
        }
    }

    if (sched->quarantined) return;

    /* Gather all currently DECODING requests (sorted by admit_seq ascending, capped to max_batch). */
    nc5f_sched_req *dec[NC5F_SCHED_MAX_BATCH];
    uint32_t n_dec = 0u;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        nc5f_sched_req *r = &sched->reqs[i];
        if (!r->in_use || r->state != NC5F_REQ_DECODING) continue;
        if (n_dec < sched->cfg.max_batch) {
            uint32_t pos = n_dec++;
            while (pos > 0u && dec[pos - 1u]->admit_seq > r->admit_seq) {
                dec[pos] = dec[pos - 1u];
                pos--;
            }
            dec[pos] = r;
        } else if (r->admit_seq < dec[n_dec - 1u]->admit_seq) {
            uint32_t pos = n_dec - 1u;
            while (pos > 0u && dec[pos - 1u]->admit_seq > r->admit_seq) {
                dec[pos] = dec[pos - 1u];
                pos--;
            }
            dec[pos] = r;
        }
    }

    /* Inspect any PREFILLING or oldest PAUSED request. */
    nc5f_sched_req *pf = NULL;
    nc5f_sched_req *paused = NULL;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        nc5f_sched_req *r = &sched->reqs[i];
        if (!r->in_use) continue;
        if (r->state == NC5F_REQ_PREFILLING && !pf) pf = r;
        if (r->state == NC5F_REQ_PAUSED) {
            if (!paused || r->admit_seq < paused->admit_seq) paused = r;
        }
    }

    /* 1. Active decoding batch handling:
     * - If max_batch == 1 OR batch is already full (n_dec >= max_batch): decode immediately.
     * - If n_dec < max_batch and a newcomer can join the decode batch:
     *   * Short newcomer (rem <= preempt_max_short_tokens): prefill/admit right away so concurrent
     *     short/medium prompts join the batch immediately.
     *   * Long newcomer: interleave 1 prefill chunk every decode_per_prefill_chunk decode steps so
     *     existing decoders stream smoothly while the newcomer prefills and joins the batch. */
    if (n_dec > 0u) {
        if (n_dec >= sched->cfg.max_batch) {
            sched->decodes_since_prefill = 0u;
            emit_decode_batch(dec, n_dec, out_action);
            return;
        }

        nc5f_sched_req *wait_any = find_waiting_fifo(sched, false, reclaimable_slots, reclaimable_pages);
        nc5f_sched_req *wait_short = find_waiting_fifo(sched, true, reclaimable_slots, reclaimable_pages);
        const bool has_growth_work = (pf != NULL) || (paused != NULL) || (wait_any != NULL);
        if (!has_growth_work) {
            sched->decodes_since_prefill = 0u;
            emit_decode_batch(dec, n_dec, out_action);
            return;
        }

        const uint32_t fast_join = sched->cfg.fast_join_max_tokens;
        const bool paused_capped_g = (paused != NULL && paused->preempt_count >= sched->cfg.max_preemptions_per_req);
        const bool oldest_wait_capped_g =
            (wait_any != NULL && wait_short != NULL && wait_any != wait_short &&
             wait_any->admit_seq < wait_short->admit_seq &&
             wait_any->preempt_count >= sched->cfg.max_preemptions_per_req);
        const bool can_fast_wait =
            (wait_short != NULL && wait_short->prompt_len <= fast_join &&
             !paused_capped_g && !oldest_wait_capped_g &&
             (sched->cfg.preempt_enabled || wait_any == wait_short));
        /* Only truly tiny prompts (<= fast_join_max_tokens, default 128) bypass interleaving.
         * Medium/long prompts (> fast_join_max_tokens) interleave 1 chunk every decode_per_prefill_chunk
         * decode steps all the way through their final chunk so active decoders never stall. */
        const bool short_growth =
            (pf != NULL && pf->prompt_len <= fast_join) ||
            (pf == NULL && can_fast_wait) ||
            (pf == NULL && paused != NULL && paused->prompt_len <= fast_join);

        if (!short_growth &&
            sched->cfg.decode_per_prefill_chunk > 0u &&
            sched->decodes_since_prefill < sched->cfg.decode_per_prefill_chunk) {
            sched->decodes_since_prefill++;
            emit_decode_batch(dec, n_dec, out_action);
            return;
        }
        /* Fall through to advance/start 1 prefill step to grow the decode batch! */
    }

    /* 2. Check currently PREFILLING request (with optional short-request chunk-boundary preemption). */
    if (pf) {
        const uint32_t rem = (pf->prompt_len > pf->done_tokens) ? (pf->prompt_len - pf->done_tokens) : 0u;
        if (sched->cfg.preempt_enabled &&
            rem > sched->cfg.preempt_min_rem_tokens &&
            pf->preempt_count < sched->cfg.max_preemptions_per_req) {
            nc5f_sched_req *sh = find_waiting_fifo(sched, true, reclaimable_slots, reclaimable_pages);
            if (sh) {
                pf->state = NC5F_REQ_PAUSED;
                pf->preempt_count++;
                sched->total_preemptions++;
                out_action->kind = NC5F_ACTION_PREEMPT_AND_START;
                out_action->req_id = sh->req_id;
                out_action->preempt_req_id = pf->req_id;
                return;
            }
        }
        sched->decodes_since_prefill = 0u;
        out_action->kind = NC5F_ACTION_RUN_PREFILL_CHUNK;
        out_action->req_id = pf->req_id;
        out_action->slot_id = pf->slot_id;
        return;
    }

    /* 3. If a short waiting request fits (and won't starve a capped PAUSED or older WAITING request),
     * run it first and charge the bypass against paused and/or the oldest eligible unstarted waiter. */
    nc5f_sched_req *oldest_wait = find_waiting_fifo(sched, false, reclaimable_slots, reclaimable_pages);
    const bool paused_capped = (paused != NULL && paused->preempt_count >= sched->cfg.max_preemptions_per_req);
    if (sched->cfg.preempt_enabled && !paused_capped) {
        nc5f_sched_req *sh = find_waiting_fifo(sched, true, reclaimable_slots, reclaimable_pages);
        if (sh) {
            const bool jumps_wait = (oldest_wait != NULL && oldest_wait != sh &&
                                     oldest_wait->admit_seq < sh->admit_seq);
            const bool wait_capped = jumps_wait &&
                                     (oldest_wait->preempt_count >= sched->cfg.max_preemptions_per_req);
            if (!wait_capped) {
                bool preempted = false;
                if (paused) {
                    paused->preempt_count++;
                    preempted = true;
                }
                if (jumps_wait) {
                    oldest_wait->preempt_count++;
                    preempted = true;
                }
                if (preempted) sched->total_preemptions++;
                out_action->kind = NC5F_ACTION_START_WAITING;
                out_action->req_id = sh->req_id;
                return;
            }
        }
    }

    /* 4. Resume oldest PAUSED prefill. */
    if (paused) {
        paused->state = NC5F_REQ_PREFILLING;
        sched->decodes_since_prefill = 0u;
        out_action->kind = NC5F_ACTION_RESUME_PAUSED;
        out_action->req_id = paused->req_id;
        out_action->slot_id = paused->slot_id;
        return;
    }

    /* 5. Admit oldest WAITING request that fits in available slots + pages. */
    nc5f_sched_req *w = find_waiting_fifo(sched, false, reclaimable_slots, reclaimable_pages);
    if (w) {
        out_action->kind = NC5F_ACTION_START_WAITING;
        out_action->req_id = w->req_id;
        return;
    }

    /* Fallback: if we fell through with active decoders (e.g. waiter no longer fits), decode them! */
    if (n_dec > 0u) {
        sched->decodes_since_prefill = 0u;
        emit_decode_batch(dec, n_dec, out_action);
    }
}

bool nc5f_scheduler_on_started(nc5f_scheduler *sched, uint64_t req_id, uint32_t slot_id, uint32_t reused_len)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r || r->state != NC5F_REQ_WAITING) return false;
    r->state = NC5F_REQ_PREFILLING;
    r->slot_id = slot_id;
    r->has_slot = true;
    r->done_tokens = (reused_len <= r->prompt_len) ? reused_len : r->prompt_len;
    return true;
}

bool nc5f_scheduler_update_prompt_len(nc5f_scheduler *sched, uint64_t req_id, uint32_t prompt_len)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r) return false;
    r->prompt_len = prompt_len;
    r->admit_pages = nc5f_kv_pages_for_tokens(prompt_len);
    if (r->done_tokens > prompt_len) r->done_tokens = prompt_len;
    return true;
}

bool nc5f_scheduler_set_admit_pages(nc5f_scheduler *sched, uint64_t req_id, uint32_t admit_pages)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r || r->state != NC5F_REQ_WAITING) return false;
    r->admit_pages = admit_pages;
    return true;
}

bool nc5f_scheduler_on_prefill_progress(nc5f_scheduler *sched, uint64_t req_id, uint32_t done_tokens)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r || (r->state != NC5F_REQ_PREFILLING && r->state != NC5F_REQ_PAUSED)) return false;
    r->done_tokens = (done_tokens <= r->prompt_len) ? done_tokens : r->prompt_len;
    return true;
}

bool nc5f_scheduler_on_prefill_done(nc5f_scheduler *sched, uint64_t req_id)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r || r->state != NC5F_REQ_PREFILLING) return false;
    r->done_tokens = r->prompt_len;
    r->state = NC5F_REQ_DECODING;
    return true;
}

bool nc5f_scheduler_on_finish(nc5f_scheduler *sched, uint64_t req_id, bool cancelled)
{
    nc5f_sched_req *r = find_req(sched, req_id);
    if (!r) return false;
    if (cancelled) sched->total_cancelled++;
    else sched->total_completed++;
    memset(r, 0, sizeof *r);
    return true;
}

uint32_t nc5f_scheduler_queue_depth(const nc5f_scheduler *sched)
{
    if (!sched) return 0u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (sched->reqs[i].in_use && sched->reqs[i].state == NC5F_REQ_WAITING) n++;
    }
    return n;
}

uint32_t nc5f_scheduler_active_count(const nc5f_scheduler *sched)
{
    if (!sched) return 0u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (sched->reqs[i].in_use && sched->reqs[i].state != NC5F_REQ_WAITING) n++;
    }
    return n;
}

uint32_t nc5f_scheduler_decoding_count(const nc5f_scheduler *sched)
{
    if (!sched) return 0u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (sched->reqs[i].in_use && sched->reqs[i].state == NC5F_REQ_DECODING) n++;
    }
    return n;
}

const char *nc5f_scheduler_phase_name(const nc5f_scheduler *sched)
{
    if (!sched) return "idle";
    if (sched->quarantined) return "quarantined";
    if (sched->stopping) return "stopping";
    bool has_dec = false, has_pf = false, has_wait = false;
    for (uint32_t i = 0u; i < sched->cfg.max_queue; ++i) {
        if (!sched->reqs[i].in_use) continue;
        if (sched->reqs[i].state == NC5F_REQ_DECODING) has_dec = true;
        else if (sched->reqs[i].state == NC5F_REQ_PREFILLING || sched->reqs[i].state == NC5F_REQ_PAUSED) has_pf = true;
        else if (sched->reqs[i].state == NC5F_REQ_WAITING) has_wait = true;
    }
    if (has_dec) return "decoding";
    if (has_pf) return "prefilling";
    if (has_wait) return "queued";
    return "idle";
}

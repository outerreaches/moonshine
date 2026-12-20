#include "ergo_expert_cache.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    bool     occupied;
    bool     filling;
    bool     from_prefill;
    uint16_t layer;
    uint16_t expert;
} SlotEntry;

typedef struct {
    uint32_t slot;
    double   raw_score;
    uint64_t last_touch;
    uint32_t touch_count;
} ExpertMeta;

typedef struct {
    uint16_t expert;
    uint32_t dst_slot;
    bool     evicted;
    uint16_t victim_layer;
    uint16_t victim_expert;
} PendingAdmit;

typedef struct {
    uint16_t expert;
    double   delta_score;
} PendingTouch;

struct ergo_expert_cache {
    uint16_t          layer_count;
    uint16_t          experts_per_layer;
    uint16_t          slots_per_layer;
    uint32_t          local_slots;
    uint32_t          remote_slots;
    uint32_t          total_slots;
    uint32_t          total_experts;
    ergo_cache_policy policy;
    double            half_life_tokens;
    double            inv_decay_per_layer;
    double            inv_decay_per_token;
    bool              admission_filter;

    double           *layer_weight_scale; /* [layer_count] for per-layer DLFU */
    double            global_weight_scale;
    uint64_t          touch_counter;

    SlotEntry        *slots;   /* [total_slots] */
    ExpertMeta       *experts; /* [layer_count * experts_per_layer] */

    /* Staged transactional plan (at most one active plan at a time). */
    bool              plan_active;
    bool              plan_is_prefill;
    uint16_t          plan_layer;
    uint32_t          plan_chunk_tokens;
    uint32_t          plan_hits;
    uint32_t          plan_misses;
    uint32_t          plan_filtered;
    uint32_t          plan_filtered_prefill;
    uint64_t          plan_filtered_age_sum;
    uint32_t          plan_touch_count;
    uint32_t          plan_admit_count;
    PendingTouch     *plan_touches; /* [experts_per_layer] */
    PendingAdmit     *plan_admits;  /* [experts_per_layer] */
    uint8_t          *scratch_slot_busy; /* [total_slots] */
    uint8_t          *scratch_prot;      /* [experts_per_layer] */

    ergo_expert_cache_stats stats;
};

static void set_err(char *error, size_t size, const char *fmt, ...)
{
    if (!error || size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

static inline bool is_global_policy(ergo_cache_policy p)
{
    return p == ERGO_CACHE_POLICY_GLOBAL_LRU ||
           p == ERGO_CACHE_POLICY_GLOBAL_DLFU;
}

static inline bool is_dlfu_policy(ergo_cache_policy p)
{
    return p == ERGO_CACHE_POLICY_PER_LAYER_DLFU ||
           p == ERGO_CACHE_POLICY_GLOBAL_DLFU;
}

static inline uint32_t expert_idx(const ergo_expert_cache *c,
                                  uint16_t                 layer,
                                  uint16_t                 expert)
{
    return (uint32_t)layer * (uint32_t)c->experts_per_layer + (uint32_t)expert;
}

static void maybe_renormalize(ergo_expert_cache *c, uint16_t layer)
{
    if (!is_dlfu_policy(c->policy)) return;
    if (is_global_policy(c->policy)) {
        if (c->global_weight_scale > 1e100) {
            const double inv = 1.0 / c->global_weight_scale;
            for (uint32_t i = 0u; i < c->total_experts; i++) {
                c->experts[i].raw_score *= inv;
            }
            c->global_weight_scale = 1.0;
        }
    } else {
        if (c->layer_weight_scale[layer] > 1e100) {
            const double inv = 1.0 / c->layer_weight_scale[layer];
            const uint32_t base = (uint32_t)layer * (uint32_t)c->experts_per_layer;
            for (uint32_t e = 0u; e < c->experts_per_layer; e++) {
                c->experts[base + e].raw_score *= inv;
            }
            c->layer_weight_scale[layer] = 1.0;
        }
    }
}

/* Pick a free slot or the coldest evictable slot in [slot_begin, slot_end).
 * Returns true and writes *out_slot / *out_evicted when a slot is available
 * (and passes admission_filter if enabled). */
static bool select_slot_two_ranges(const ergo_expert_cache *c,
                                   uint32_t                 b0,
                                   uint32_t                 e0,
                                   uint32_t                 b1,
                                   uint32_t                 e1,
                                   uint16_t                 cur_layer,
                                   const uint8_t           *prot_cur_layer,
                                   const uint8_t           *slot_used_in_plan,
                                   double                   cand_score,
                                   bool                     apply_filter,
                                   uint32_t                *out_slot,
                                   bool                    *out_evicted,
                                   uint32_t                *out_blocking_slot)
{
    if (out_blocking_slot) *out_blocking_slot = ERGO_EXPERT_CACHE_NO_SLOT;
    const uint32_t begins[2] = { b0, b1 };
    const uint32_t ends[2] = { e0, e1 };

    /* 1. Prefer any completely free non-filling slot first (in range order). */
    for (int r = 0; r < 2; r++) {
        for (uint32_t s = begins[r]; s < ends[r]; s++) {
            if (slot_used_in_plan && slot_used_in_plan[s]) continue;
            if (!c->slots[s].occupied && !c->slots[s].filling) {
                *out_slot = s;
                *out_evicted = false;
                return true;
            }
        }
    }

    /* 2. Scan for the globally coldest non-protected, non-filling resident slot
     *    (range order breaks exact score+touch ties evenly across tiers). */
    const bool dlfu = is_dlfu_policy(c->policy);
    uint32_t best_slot = ERGO_EXPERT_CACHE_NO_SLOT;
    double best_score = 0.0;
    uint64_t best_touch = UINT64_MAX;

    for (int r = 0; r < 2; r++) {
        for (uint32_t s = begins[r]; s < ends[r]; s++) {
            if (slot_used_in_plan && slot_used_in_plan[s]) continue;
            const SlotEntry *se = &c->slots[s];
            if (!se->occupied || se->filling) continue;
            if (prot_cur_layer && se->layer == cur_layer && prot_cur_layer[se->expert]) continue;

            const ExpertMeta *em = &c->experts[expert_idx(c, se->layer, se->expert)];
            if (best_slot == ERGO_EXPERT_CACHE_NO_SLOT) {
                best_slot = s;
                best_score = em->raw_score;
                best_touch = em->last_touch;
            } else if (dlfu) {
                if (em->raw_score < best_score ||
                    (em->raw_score == best_score && em->last_touch < best_touch)) {
                    best_slot = s;
                    best_score = em->raw_score;
                    best_touch = em->last_touch;
                }
            } else {
                if (em->last_touch < best_touch) {
                    best_slot = s;
                    best_touch = em->last_touch;
                }
            }
        }
    }

    if (best_slot == ERGO_EXPERT_CACHE_NO_SLOT) {
        return false;
    }
    if (dlfu && apply_filter && cand_score < best_score) {
        if (out_blocking_slot) *out_blocking_slot = best_slot;
        return false;
    }
    *out_slot = best_slot;
    *out_evicted = true;
    return true;
}

static bool select_slot(const ergo_expert_cache *c,
                        uint32_t                 slot_begin,
                        uint32_t                 slot_end,
                        uint16_t                 cur_layer,
                        const uint8_t           *prot_cur_layer,
                        const uint8_t           *slot_used_in_plan,
                        double                   cand_score,
                        bool                     apply_filter,
                        uint32_t                *out_slot,
                        bool                    *out_evicted,
                        uint32_t                *out_blocking_slot)
{
    return select_slot_two_ranges(c, slot_begin, slot_end, 0u, 0u,
                                  cur_layer, prot_cur_layer, slot_used_in_plan,
                                  cand_score, apply_filter, out_slot, out_evicted,
                                  out_blocking_slot);
}

typedef struct {
    uint16_t expert;
    uint16_t rank;
    double   prospective_score;
    uint64_t prev_touch;
} MissCandidate;

static int cmp_miss_desc(const void *a, const void *b)
{
    const MissCandidate *ma = (const MissCandidate *)a;
    const MissCandidate *mb = (const MissCandidate *)b;
    if (ma->prospective_score > mb->prospective_score) return -1;
    if (ma->prospective_score < mb->prospective_score) return 1;
    if (ma->prev_touch > mb->prev_touch) return -1;
    if (ma->prev_touch < mb->prev_touch) return 1;
    return (ma->rank < mb->rank) ? -1 : 1;
}

bool ergo_expert_cache_create_tiered(ergo_expert_cache **out,
                                     uint16_t            layer_count,
                                     uint16_t            experts_per_layer,
                                     uint16_t            local_slots_per_layer,
                                     uint32_t            remote_total_slots,
                                     ergo_cache_policy   policy,
                                     double              half_life_tokens,
                                     bool                admission_filter,
                                     char               *error,
                                     size_t              error_size)
{
    if (out) *out = NULL;
    if (error && error_size) error[0] = '\0';
    if (!out || layer_count == 0u || experts_per_layer == 0u) {
        set_err(error, error_size, "invalid ergo_expert_cache arguments");
        return false;
    }
    if (half_life_tokens <= 0.0) {
        half_life_tokens = 16.0;
    }

    ergo_expert_cache *c = (ergo_expert_cache *)calloc(1u, sizeof *c);
    if (!c) {
        set_err(error, error_size, "OOM allocating ergo_expert_cache");
        return false;
    }
    c->layer_count = layer_count;
    c->experts_per_layer = experts_per_layer;
    c->slots_per_layer = local_slots_per_layer;
    c->local_slots = (uint32_t)layer_count * (uint32_t)local_slots_per_layer;
    c->remote_slots = remote_total_slots;
    c->total_slots = c->local_slots + c->remote_slots;
    c->total_experts = (uint32_t)layer_count * (uint32_t)experts_per_layer;
    c->policy = policy;
    c->half_life_tokens = half_life_tokens;
    c->admission_filter = admission_filter;
    c->inv_decay_per_token = pow(2.0, 1.0 / half_life_tokens);
    c->inv_decay_per_layer = pow(2.0, 1.0 / (half_life_tokens * (double)layer_count));
    c->global_weight_scale = 1.0;

    c->layer_weight_scale = (double *)malloc((size_t)layer_count * sizeof(double));
    c->experts = (ExpertMeta *)calloc(c->total_experts, sizeof(ExpertMeta));
    c->plan_touches = (PendingTouch *)calloc(experts_per_layer, sizeof(PendingTouch));
    c->plan_admits = (PendingAdmit *)calloc(experts_per_layer, sizeof(PendingAdmit));
    c->scratch_prot = (uint8_t *)calloc(experts_per_layer, sizeof(uint8_t));
    if (c->total_slots > 0u) {
        c->slots = (SlotEntry *)calloc(c->total_slots, sizeof(SlotEntry));
        c->scratch_slot_busy = (uint8_t *)calloc(c->total_slots, sizeof(uint8_t));
    }

    if (!c->layer_weight_scale || !c->experts || !c->plan_touches ||
        !c->plan_admits || !c->scratch_prot ||
        (c->total_slots > 0u && (!c->slots || !c->scratch_slot_busy))) {
        ergo_expert_cache_destroy(c);
        set_err(error, error_size, "OOM allocating ergo_expert_cache tables");
        return false;
    }
    for (uint16_t l = 0u; l < layer_count; l++) {
        c->layer_weight_scale[l] = 1.0;
    }
    for (uint32_t i = 0u; i < c->total_experts; i++) {
        c->experts[i].slot = ERGO_EXPERT_CACHE_NO_SLOT;
    }

    *out = c;
    return true;
}

bool ergo_expert_cache_create(ergo_expert_cache **out,
                              uint16_t            layer_count,
                              uint16_t            experts_per_layer,
                              uint16_t            slots_per_layer,
                              ergo_cache_policy   policy,
                              double              half_life_tokens,
                              bool                admission_filter,
                              char               *error,
                              size_t              error_size)
{
    return ergo_expert_cache_create_tiered(out, layer_count, experts_per_layer,
                                           slots_per_layer, 0u, policy,
                                           half_life_tokens, admission_filter,
                                           error, error_size);
}

void ergo_expert_cache_destroy(ergo_expert_cache *c)
{
    if (!c) return;
    free(c->layer_weight_scale);
    free(c->slots);
    free(c->experts);
    free(c->plan_touches);
    free(c->plan_admits);
    free(c->scratch_slot_busy);
    free(c->scratch_prot);
    free(c);
}

uint32_t ergo_expert_cache_lookup(const ergo_expert_cache *c,
                                  uint16_t                 layer,
                                  uint16_t                 expert_id)
{
    if (!c || layer >= c->layer_count || expert_id >= c->experts_per_layer) {
        return ERGO_EXPERT_CACHE_NO_SLOT;
    }
    return c->experts[expert_idx(c, layer, expert_id)].slot;
}

bool ergo_expert_cache_plan(ergo_expert_cache        *c,
                            uint16_t                  layer,
                            const uint16_t           *expert_ids,
                            uint16_t                  expert_count,
                            ergo_expert_cache_access *accesses,
                            char                     *error,
                            size_t                    error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!c || layer >= c->layer_count || !expert_ids || !accesses ||
        expert_count == 0u || expert_count > c->experts_per_layer) {
        set_err(error, error_size, "invalid ergo_expert_cache_plan arguments");
        return false;
    }
    if (c->plan_active) {
        set_err(error, error_size, "ergo_expert_cache already has a pending plan");
        return false;
    }

    memset(c->scratch_prot, 0, c->experts_per_layer);
    if (c->total_slots > 0u) {
        memset(c->scratch_slot_busy, 0, c->total_slots);
    }

    /* For global DLFU, advance global_weight_scale once at layer 0 of each
     * decode token so all 63 layers of the same token share an exact 1:1 scale. */
    const double step_weight =
        is_global_policy(c->policy)
            ? ((layer == 0u) ? (c->global_weight_scale * c->inv_decay_per_token)
                             : c->global_weight_scale)
            : (c->layer_weight_scale[layer] * c->inv_decay_per_token);

    MissCandidate misses[512];
    uint16_t miss_n = 0u;
    uint32_t hits = 0u;
    uint32_t touch_n = 0u;

    for (uint16_t r = 0u; r < expert_count; r++) {
        const uint16_t e = expert_ids[r];
        if (e >= c->experts_per_layer) {
            set_err(error, error_size, "expert_id %u out of range", e);
            return false;
        }
        memset(&accesses[r], 0, sizeof accesses[r]);
        accesses[r].source_slot = ERGO_EXPERT_CACHE_NO_SLOT;
        accesses[r].destination_slot = ERGO_EXPERT_CACHE_NO_SLOT;

        const bool first_seen = (c->scratch_prot[e] == 0u);
        c->scratch_prot[e] = 1u;

        const ExpertMeta *em = &c->experts[expert_idx(c, layer, e)];
        if (em->slot != ERGO_EXPERT_CACHE_NO_SLOT) {
            accesses[r].hit = true;
            accesses[r].source_slot = em->slot;
            hits++;
        } else if (first_seen) {
            if (miss_n < 512u) {
                misses[miss_n].expert = e;
                misses[miss_n].rank = r;
                misses[miss_n].prospective_score = em->raw_score + step_weight;
                misses[miss_n].prev_touch = em->last_touch;
                miss_n++;
            }
        }
        if (first_seen) {
            c->plan_touches[touch_n].expert = e;
            c->plan_touches[touch_n].delta_score = step_weight;
            touch_n++;
        }
    }

    /* Sort misses by descending prospective score so hottest misses claim
     * free/coldest slots first when competing in a single batch. */
    if (miss_n > 1u && is_dlfu_policy(c->policy)) {
        qsort(misses, miss_n, sizeof(MissCandidate), cmp_miss_desc);
    }

    const uint32_t slot_begin = is_global_policy(c->policy)
                                    ? 0u
                                    : (uint32_t)layer * (uint32_t)c->slots_per_layer;
    /* Decode admissions always target local L1 slots [0, local_slots); evicted
     * warm victims are demoted asynchronously to remote L2 [local_slots, total_slots). */
    const uint32_t slot_end = is_global_policy(c->policy)
                                  ? c->local_slots
                                  : slot_begin + (uint32_t)c->slots_per_layer;

    uint32_t admit_n = 0u;
    uint32_t filtered = 0u;
    uint32_t filtered_prefill = 0u;
    uint64_t filtered_age_sum = 0u;
    if (slot_end > slot_begin) {
        for (uint16_t i = 0u; i < miss_n; i++) {
            uint32_t dst = ERGO_EXPERT_CACHE_NO_SLOT;
            uint32_t blocking_slot = ERGO_EXPERT_CACHE_NO_SLOT;
            bool evicted = false;
            if (select_slot(c, slot_begin, slot_end, layer, c->scratch_prot,
                            c->scratch_slot_busy, misses[i].prospective_score,
                            c->admission_filter, &dst, &evicted, &blocking_slot)) {
                c->scratch_slot_busy[dst] = 1u;
                accesses[misses[i].rank].admit = true;
                accesses[misses[i].rank].destination_slot = dst;
                accesses[misses[i].rank].evicted = evicted;
                accesses[misses[i].rank].victim_layer = evicted ? c->slots[dst].layer : 0u;
                accesses[misses[i].rank].victim_expert = evicted ? c->slots[dst].expert : 0u;
                PendingAdmit *pa = &c->plan_admits[admit_n++];
                pa->expert = misses[i].expert;
                pa->dst_slot = dst;
                pa->evicted = evicted;
                pa->victim_layer = evicted ? c->slots[dst].layer : 0u;
                pa->victim_expert = evicted ? c->slots[dst].expert : 0u;
            } else {
                filtered++;
                if (blocking_slot < c->total_slots && c->slots[blocking_slot].occupied) {
                    const SlotEntry *bse = &c->slots[blocking_slot];
                    if (bse->from_prefill) filtered_prefill++;
                    const ExpertMeta *bem = &c->experts[expert_idx(c, bse->layer, bse->expert)];
                    if (c->touch_counter >= bem->last_touch) {
                        filtered_age_sum += (c->touch_counter - bem->last_touch);
                    }
                }
            }
        }
    }

    c->plan_active = true;
    c->plan_is_prefill = false;
    c->plan_layer = layer;
    c->plan_chunk_tokens = 1u;
    c->plan_hits = hits;
    c->plan_misses = (uint32_t)expert_count - hits;
    c->plan_filtered = filtered;
    c->plan_filtered_prefill = filtered_prefill;
    c->plan_filtered_age_sum = filtered_age_sum;
    c->plan_touch_count = touch_n;
    c->plan_admit_count = admit_n;
    return true;
}

void ergo_expert_cache_advance_prefill_epoch(ergo_expert_cache *c,
                                             uint32_t           chunk_tokens)
{
    if (!c || chunk_tokens == 0u || !is_dlfu_policy(c->policy)) return;
    const double factor = pow(c->inv_decay_per_token, (double)chunk_tokens);
    if (is_global_policy(c->policy)) {
        c->global_weight_scale *= factor;
        maybe_renormalize(c, 0u);
    } else {
        for (uint16_t l = 0u; l < c->layer_count; l++) {
            c->layer_weight_scale[l] *= factor;
            maybe_renormalize(c, l);
        }
    }
}

bool ergo_expert_cache_plan_prefill_warm(ergo_expert_cache *c,
                                         uint16_t           layer,
                                         const double      *expert_scores,
                                         uint16_t           expert_count,
                                         const uint8_t     *protect_mask,
                                         uint32_t          *out_admit_slot,
                                         char              *error,
                                         size_t             error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!c || layer >= c->layer_count || !expert_scores || !out_admit_slot ||
        expert_count != c->experts_per_layer) {
        set_err(error, error_size, "invalid ergo_expert_cache_plan_prefill_warm arguments");
        return false;
    }
    if (c->plan_active) {
        set_err(error, error_size, "ergo_expert_cache already has a pending plan");
        return false;
    }

    for (uint16_t e = 0u; e < expert_count; e++) {
        out_admit_slot[e] = ERGO_EXPERT_CACHE_NO_SLOT;
        c->scratch_prot[e] = (protect_mask && protect_mask[e]) ? 1u : 0u;
    }
    if (c->total_slots > 0u) {
        memset(c->scratch_slot_busy, 0, c->total_slots);
    }

    /* All layers in a prefill chunk share the epoch scale already advanced by
     * ergo_expert_cache_advance_prefill_epoch(), giving exact 1:1 fairness
     * across Layer 1..Layer 63! */
    const double end_scale = is_global_policy(c->policy)
                                 ? c->global_weight_scale
                                 : c->layer_weight_scale[layer];

    MissCandidate cands[1024];
    uint16_t cand_n = 0u;
    uint32_t touch_n = 0u;

    for (uint16_t e = 0u; e < expert_count; e++) {
        if (expert_scores[e] <= 0.0) continue;
        const double delta = expert_scores[e] * end_scale;
        c->plan_touches[touch_n].expert = e;
        c->plan_touches[touch_n].delta_score = delta;
        touch_n++;

        const ExpertMeta *em = &c->experts[expert_idx(c, layer, e)];
        if (em->slot == ERGO_EXPERT_CACHE_NO_SLOT && cand_n < 1024u) {
            cands[cand_n].expert = e;
            cands[cand_n].rank = e;
            cands[cand_n].prospective_score = em->raw_score + delta;
            cands[cand_n].prev_touch = em->last_touch;
            cand_n++;
        }
    }

    if (cand_n > 1u) {
        qsort(cands, cand_n, sizeof(MissCandidate), cmp_miss_desc);
    }

    const uint32_t slot_begin = is_global_policy(c->policy)
                                    ? 0u
                                    : (uint32_t)layer * (uint32_t)c->slots_per_layer;
    const uint32_t slot_end = is_global_policy(c->policy)
                                  ? c->total_slots
                                  : slot_begin + (uint32_t)c->slots_per_layer;

    /* For per-layer policies, admit at most slots_per_layer experts from one
     * prefill chunk; for global DLFU, always enforce strict score comparison
     * when evicting so prefill warms globally hottest experts without thrash! */
    const uint32_t max_admit = is_global_policy(c->policy)
                                   ? (uint32_t)cand_n
                                   : (uint32_t)c->slots_per_layer;
    const bool filter_prefill = is_dlfu_policy(c->policy);
    const bool balance_tiers = is_global_policy(c->policy) &&
                               c->local_slots > 0u && c->remote_slots > 0u;

    uint32_t admit_n = 0u;
    uint32_t l1_admits = 0u;
    uint32_t l2_admits = 0u;
    if (slot_end > slot_begin) {
        for (uint16_t i = 0u; i < cand_n && admit_n < max_admit; i++) {
            uint32_t dst = ERGO_EXPERT_CACHE_NO_SLOT;
            bool evicted = false;
            bool picked = false;
            if (balance_tiers) {
                if (l2_admits < l1_admits) {
                    picked = select_slot_two_ranges(
                        c, c->local_slots, c->total_slots, 0u, c->local_slots,
                        layer, c->scratch_prot, c->scratch_slot_busy,
                        cands[i].prospective_score, filter_prefill, &dst, &evicted, NULL);
                } else {
                    picked = select_slot_two_ranges(
                        c, 0u, c->local_slots, c->local_slots, c->total_slots,
                        layer, c->scratch_prot, c->scratch_slot_busy,
                        cands[i].prospective_score, filter_prefill, &dst, &evicted, NULL);
                }
            } else {
                picked = select_slot(c, slot_begin, slot_end, layer, c->scratch_prot,
                                     c->scratch_slot_busy, cands[i].prospective_score,
                                     filter_prefill, &dst, &evicted, NULL);
            }
            if (picked) {
                c->scratch_slot_busy[dst] = 1u;
                out_admit_slot[cands[i].expert] = dst;
                if (dst < c->local_slots) l1_admits++;
                else l2_admits++;
                PendingAdmit *pa = &c->plan_admits[admit_n++];
                pa->expert = cands[i].expert;
                pa->dst_slot = dst;
                pa->evicted = evicted;
                pa->victim_layer = evicted ? c->slots[dst].layer : 0u;
                pa->victim_expert = evicted ? c->slots[dst].expert : 0u;
            } else if (filter_prefill && isfinite(cands[i].prospective_score)) {
                /* Candidates are sorted by decreasing prospective_score; once the
                 * remaining non-protected, non-busy slots reject this finite score,
                 * no lower-scoring candidate can qualify against the same pool. */
                break;
            }
        }
    }

    c->plan_active = true;
    c->plan_is_prefill = true;
    c->plan_layer = layer;
    c->plan_chunk_tokens = 0u;
    c->plan_hits = 0u;
    c->plan_misses = 0u;
    c->plan_filtered = 0u;
    c->plan_filtered_prefill = 0u;
    c->plan_filtered_age_sum = 0u;
    c->plan_touch_count = touch_n;
    c->plan_admit_count = admit_n;
    return true;
}

bool ergo_expert_cache_commit(ergo_expert_cache *c,
                              char              *error,
                              size_t             error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!c || !c->plan_active) {
        set_err(error, error_size, "no pending ergo_expert_cache plan to commit");
        return false;
    }

    const uint16_t layer = c->plan_layer;

    if (!c->plan_is_prefill) {
        if (is_global_policy(c->policy)) {
            if (layer == 0u) {
                c->global_weight_scale *= c->inv_decay_per_token;
            }
        } else {
            c->layer_weight_scale[layer] *= c->inv_decay_per_token;
        }
    }

    /* Update scores and LRU timestamps for touched experts. */
    c->touch_counter++;
    const uint64_t now = c->touch_counter;
    for (uint32_t i = 0u; i < c->plan_touch_count; i++) {
        const PendingTouch *pt = &c->plan_touches[i];
        ExpertMeta *em = &c->experts[expert_idx(c, layer, pt->expert)];
        em->raw_score += pt->delta_score;
        em->last_touch = now;
        em->touch_count++;
    }

    /* Apply staged slot admissions / evictions. */
    for (uint32_t i = 0u; i < c->plan_admit_count; i++) {
        const PendingAdmit *pa = &c->plan_admits[i];
        SlotEntry *se = &c->slots[pa->dst_slot];
        if (pa->evicted && se->occupied) {
            ExpertMeta *vm = &c->experts[expert_idx(c, se->layer, se->expert)];
            if (vm->slot == pa->dst_slot) {
                vm->slot = ERGO_EXPERT_CACHE_NO_SLOT;
            }
            c->stats.evictions++;
            if (!c->plan_is_prefill && se->from_prefill) {
                c->stats.evictions_prefill_victim++;
            }
        }
        if (pa->dst_slot >= c->local_slots) {
            /* Remote L2 slot filled asynchronously: keep filling=true until ACK! */
            se->occupied = false;
            se->filling = true;
            se->from_prefill = c->plan_is_prefill;
            se->layer = layer;
            se->expert = pa->expert;
        } else {
            se->occupied = true;
            se->filling = false;
            se->from_prefill = c->plan_is_prefill;
            se->layer = layer;
            se->expert = pa->expert;
            c->experts[expert_idx(c, layer, pa->expert)].slot = pa->dst_slot;
            c->stats.admissions++;
            if (c->plan_is_prefill) {
                c->stats.prefill_warm_admissions++;
            }
        }
    }

    if (!c->plan_is_prefill) {
        c->stats.batches++;
        c->stats.accesses += (uint64_t)c->plan_hits + (uint64_t)c->plan_misses;
        c->stats.hits += c->plan_hits;
        c->stats.misses += c->plan_misses;
        c->stats.filtered_misses += c->plan_filtered;
        c->stats.filtered_prefill_victim += c->plan_filtered_prefill;
        c->stats.filtered_victim_age_sum += c->plan_filtered_age_sum;
    }

    maybe_renormalize(c, layer);
    c->plan_active = false;
    return true;
}

void ergo_expert_cache_abort(ergo_expert_cache *c)
{
    if (!c) return;
    if (c->plan_active) {
        /* Callers decode directly into planned L1/L2 destination slots before
         * commit; an abort after partial writes must invalidate every planned
         * destination so no prior resident mapping can point at clobbered bytes. */
        for (uint32_t i = 0u; i < c->plan_admit_count; i++) {
            const uint32_t dst = c->plan_admits[i].dst_slot;
            if (dst >= c->total_slots) continue;
            SlotEntry *se = &c->slots[dst];
            if (se->occupied) {
                ExpertMeta *vm = &c->experts[expert_idx(c, se->layer, se->expert)];
                if (vm->slot == dst) {
                    vm->slot = ERGO_EXPERT_CACHE_NO_SLOT;
                }
            }
            se->occupied = false;
            se->filling = false;
        }
        c->plan_admit_count = 0u;
        c->plan_touch_count = 0u;
        c->plan_active = false;
    }
}

bool ergo_expert_cache_reset(ergo_expert_cache *c,
                             char              *error,
                             size_t             error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!c) {
        set_err(error, error_size, "NULL ergo_expert_cache");
        return false;
    }
    if (c->plan_active) {
        set_err(error, error_size, "cannot reset cache with pending plan");
        return false;
    }
    if (c->total_slots > 0u) {
        memset(c->slots, 0, c->total_slots * sizeof(SlotEntry));
    }
    for (uint32_t i = 0u; i < c->total_experts; i++) {
        c->experts[i].slot = ERGO_EXPERT_CACHE_NO_SLOT;
        c->experts[i].raw_score = 0.0;
        c->experts[i].last_touch = 0u;
        c->experts[i].touch_count = 0u;
    }
    for (uint16_t l = 0u; l < c->layer_count; l++) {
        c->layer_weight_scale[l] = 1.0;
    }
    c->global_weight_scale = 1.0;
    c->touch_counter = 0u;
    memset(&c->stats, 0, sizeof c->stats);
    return true;
}

uint32_t ergo_expert_cache_slot_count(const ergo_expert_cache *c)
{
    return c ? c->total_slots : 0u;
}

uint32_t ergo_expert_cache_local_slot_count(const ergo_expert_cache *c)
{
    return c ? c->local_slots : 0u;
}

bool ergo_expert_cache_reserve_remote_demotion(ergo_expert_cache *c,
                                               uint16_t           victim_layer,
                                               uint16_t           victim_expert,
                                               uint16_t           protected_layer,
                                               const uint8_t     *protected_experts,
                                               uint32_t          *out_remote_slot)
{
    if (out_remote_slot) *out_remote_slot = ERGO_EXPERT_CACHE_NO_SLOT;
    if (!c || c->remote_slots == 0u || victim_layer >= c->layer_count ||
        victim_expert >= c->experts_per_layer || !out_remote_slot) {
        return false;
    }
    const ExpertMeta *vm_in = &c->experts[expert_idx(c, victim_layer, victim_expert)];
    const double vscore = vm_in->raw_score;
    /* Mild 1.05x hysteresis against occupied L2 slots while allowing newly-evicted
     * decode victims to replace stale prefill residents in Sparky's L2 pool. */
    uint32_t dst = ERGO_EXPERT_CACHE_NO_SLOT;
    bool evicted = false;
    const double eff_score = vscore / 1.05;
    if (!select_slot(c, c->local_slots, c->total_slots, protected_layer,
                     protected_experts, NULL, eff_score, true, &dst, &evicted, NULL)) {
        return false;
    }
    SlotEntry *se = &c->slots[dst];
    if (evicted && se->occupied) {
        ExpertMeta *vm = &c->experts[expert_idx(c, se->layer, se->expert)];
        if (vm->slot == dst) {
            vm->slot = ERGO_EXPERT_CACHE_NO_SLOT;
        }
        c->stats.evictions++;
        if (se->from_prefill) c->stats.evictions_prefill_victim++;
    }
    se->occupied = false;
    se->filling = true;
    se->from_prefill = false;
    se->layer = victim_layer;
    se->expert = victim_expert;
    *out_remote_slot = dst;
    return true;
}

bool ergo_expert_cache_reserve_remote_decode_admit(ergo_expert_cache *c,
                                                   uint16_t           layer,
                                                   uint16_t           expert_id,
                                                   const uint8_t     *protected_experts,
                                                   uint32_t          *out_remote_slot)
{
    if (out_remote_slot) *out_remote_slot = ERGO_EXPERT_CACHE_NO_SLOT;
    if (!c || c->remote_slots == 0u || layer >= c->layer_count ||
        expert_id >= c->experts_per_layer || !out_remote_slot) {
        return false;
    }
    const ExpertMeta *em = &c->experts[expert_idx(c, layer, expert_id)];
    if (em->slot != ERGO_EXPERT_CACHE_NO_SLOT) {
        return false;
    }
    const double step_weight =
        is_global_policy(c->policy)
            ? ((layer == 0u) ? (c->global_weight_scale * c->inv_decay_per_token)
                             : c->global_weight_scale)
            : (c->layer_weight_scale[layer] * c->inv_decay_per_token);
    const double prospective = em->raw_score + step_weight;
    uint32_t dst = ERGO_EXPERT_CACHE_NO_SLOT;
    uint32_t blocking_slot = ERGO_EXPERT_CACHE_NO_SLOT;
    bool evicted = false;
    if (!select_slot(c, c->local_slots, c->total_slots, layer,
                     protected_experts, NULL, prospective, c->admission_filter,
                     &dst, &evicted, &blocking_slot)) {
        c->stats.filtered_misses++;
        if (blocking_slot < c->total_slots && c->slots[blocking_slot].occupied) {
            const SlotEntry *bse = &c->slots[blocking_slot];
            if (bse->from_prefill) c->stats.filtered_prefill_victim++;
            const ExpertMeta *bem = &c->experts[expert_idx(c, bse->layer, bse->expert)];
            if (c->touch_counter >= bem->last_touch) {
                c->stats.filtered_victim_age_sum += (c->touch_counter - bem->last_touch);
            }
        }
        return false;
    }
    SlotEntry *se = &c->slots[dst];
    if (evicted && se->occupied) {
        ExpertMeta *vm = &c->experts[expert_idx(c, se->layer, se->expert)];
        if (vm->slot == dst) {
            vm->slot = ERGO_EXPERT_CACHE_NO_SLOT;
        }
        c->stats.evictions++;
        if (se->from_prefill) c->stats.evictions_prefill_victim++;
    }
    se->occupied = false;
    se->filling = true;
    se->from_prefill = false;
    se->layer = layer;
    se->expert = expert_id;
    *out_remote_slot = dst;
    return true;
}

void ergo_expert_cache_complete_remote_decode_admit(ergo_expert_cache *c,
                                                    uint32_t           remote_slot,
                                                    uint16_t           layer,
                                                    uint16_t           expert_id)
{
    if (!c || layer >= c->layer_count || expert_id >= c->experts_per_layer) {
        return;
    }
    const double step_weight = is_global_policy(c->policy)
                                   ? c->global_weight_scale
                                   : c->layer_weight_scale[layer];
    ExpertMeta *em = &c->experts[expert_idx(c, layer, expert_id)];
    em->raw_score += step_weight;
    em->last_touch = ++c->touch_counter;
    em->touch_count++;
    if (remote_slot != ERGO_EXPERT_CACHE_NO_SLOT) {
        ergo_expert_cache_complete_remote_fill(c, remote_slot, layer, expert_id);
    }
}

void ergo_expert_cache_complete_remote_fill(ergo_expert_cache *c,
                                            uint32_t           remote_slot,
                                            uint16_t           layer,
                                            uint16_t           expert_id)
{
    if (!c || remote_slot < c->local_slots || remote_slot >= c->total_slots ||
        layer >= c->layer_count || expert_id >= c->experts_per_layer) {
        return;
    }
    SlotEntry *se = &c->slots[remote_slot];
    if (!se->filling) {
        return; /* Stale ACK from an aborted or reset plan: ignore safely. */
    }
    se->filling = false;
    ExpertMeta *em = &c->experts[expert_idx(c, layer, expert_id)];
    if (em->slot != ERGO_EXPERT_CACHE_NO_SLOT) {
        /* Already re-admitted into L1 while transfer was in flight: keep exclusive! */
        se->occupied = false;
        return;
    }
    se->occupied = true;
    se->layer = layer;
    se->expert = expert_id;
    em->slot = remote_slot;
    c->stats.admissions++;
}

void ergo_expert_cache_cancel_remote_fill(ergo_expert_cache *c,
                                          uint32_t           remote_slot)
{
    if (!c || remote_slot < c->local_slots || remote_slot >= c->total_slots) {
        return;
    }
    SlotEntry *se = &c->slots[remote_slot];
    if (se->occupied) {
        ExpertMeta *vm = &c->experts[expert_idx(c, se->layer, se->expert)];
        if (vm->slot == remote_slot) {
            vm->slot = ERGO_EXPERT_CACHE_NO_SLOT;
        }
    }
    se->filling = false;
    se->occupied = false;
}

uint32_t ergo_expert_cache_layer_resident_count(const ergo_expert_cache *c,
                                                uint16_t                 layer)
{
    if (!c || layer >= c->layer_count) return 0u;
    uint32_t cnt = 0u;
    const uint32_t base = (uint32_t)layer * (uint32_t)c->experts_per_layer;
    for (uint16_t e = 0u; e < c->experts_per_layer; e++) {
        if (c->experts[base + e].slot != ERGO_EXPERT_CACHE_NO_SLOT) {
            cnt++;
        }
    }
    return cnt;
}

void ergo_expert_cache_get_stats(const ergo_expert_cache *c,
                                 ergo_expert_cache_stats *stats)
{
    if (!stats) return;
    memset(stats, 0, sizeof *stats);
    if (!c) return;
    *stats = c->stats;
}

bool ergo_expert_cache_set_half_life(ergo_expert_cache *c,
                                     double             half_life_tokens)
{
    if (!c || c->plan_active || !isfinite(half_life_tokens) ||
        half_life_tokens <= 0.0) {
        return false;
    }
    c->half_life_tokens = half_life_tokens;
    c->inv_decay_per_token = pow(2.0, 1.0 / half_life_tokens);
    c->inv_decay_per_layer =
        pow(2.0, 1.0 / (half_life_tokens * (double)c->layer_count));
    return true;
}

double ergo_expert_cache_get_half_life(const ergo_expert_cache *c)
{
    return c ? c->half_life_tokens : 0.0;
}

const char *ergo_cache_policy_name(ergo_cache_policy policy)
{
    switch (policy) {
        case ERGO_CACHE_POLICY_PER_LAYER_LRU: return "lru";
        case ERGO_CACHE_POLICY_PER_LAYER_DLFU: return "dlfu";
        case ERGO_CACHE_POLICY_GLOBAL_LRU: return "global-lru";
        case ERGO_CACHE_POLICY_GLOBAL_DLFU: return "global-dlfu";
        default: return "unknown";
    }
}

bool ergo_cache_policy_parse(const char *text, ergo_cache_policy *out)
{
    if (!text || !out) return false;
    if (strcmp(text, "lru") == 0 || strcmp(text, "per-layer-lru") == 0) {
        *out = ERGO_CACHE_POLICY_PER_LAYER_LRU;
        return true;
    }
    if (strcmp(text, "dlfu") == 0 || strcmp(text, "per-layer-dlfu") == 0) {
        *out = ERGO_CACHE_POLICY_PER_LAYER_DLFU;
        return true;
    }
    if (strcmp(text, "global-lru") == 0) {
        *out = ERGO_CACHE_POLICY_GLOBAL_LRU;
        return true;
    }
    if (strcmp(text, "global-dlfu") == 0) {
        *out = ERGO_CACHE_POLICY_GLOBAL_DLFU;
        return true;
    }
    return false;
}

#ifndef ERGO_EXPERT_CACHE_H
#define ERGO_EXPERT_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_EXPERT_CACHE_NO_SLOT UINT32_MAX

typedef enum {
    ERGO_CACHE_POLICY_PER_LAYER_LRU = 0,
    ERGO_CACHE_POLICY_PER_LAYER_DLFU = 1,
    ERGO_CACHE_POLICY_GLOBAL_LRU = 2,
    ERGO_CACHE_POLICY_GLOBAL_DLFU = 3,
} ergo_cache_policy;

typedef struct ergo_expert_cache ergo_expert_cache;

typedef struct {
    bool     hit;
    bool     admit;
    uint32_t source_slot;
    uint32_t destination_slot;
} ergo_expert_cache_access;

typedef struct {
    uint64_t batches;
    uint64_t accesses;
    uint64_t hits;
    uint64_t misses;
    uint64_t admissions;
    uint64_t evictions;
    uint64_t prefill_warm_admissions;
    uint64_t filtered_misses;
} ergo_expert_cache_stats;

/* Create an Ergo routed-expert cache controller.
 * Physical slot storage [0, layer_count * slots_per_layer) is caller-owned.
 * half_life_tokens controls exponential decay for DLFU policies (default 16.0).
 * When admission_filter is true on DLFU policies, a miss only evicts a full
 * cache slot when its prospective decayed score beats the coldest victim. */
bool ergo_expert_cache_create(ergo_expert_cache **out,
                              uint16_t            layer_count,
                              uint16_t            experts_per_layer,
                              uint16_t            slots_per_layer,
                              ergo_cache_policy   policy,
                              double              half_life_tokens,
                              bool                admission_filter,
                              char               *error,
                              size_t              error_size);

void ergo_expert_cache_destroy(ergo_expert_cache *cache);

/* O(1) read-only resident slot query (returns ERGO_EXPERT_CACHE_NO_SLOT on miss). */
uint32_t ergo_expert_cache_lookup(const ergo_expert_cache *cache,
                                  uint16_t                 layer,
                                  uint16_t                 expert_id);

/* Two-phase transactional decode plan: does not mutate live mappings until
 * ergo_expert_cache_commit(). Protects all selected experts in the batch from
 * eviction so an admission never clobbers a hit read by the GPU. */
bool ergo_expert_cache_plan(ergo_expert_cache        *cache,
                            uint16_t                  layer,
                            const uint16_t           *expert_ids,
                            uint16_t                  expert_count,
                            ergo_expert_cache_access *accesses,
                            char                     *error,
                            size_t                    error_size);

/* Advance decay epoch once for a prefill chunk of `chunk_tokens` tokens so
 * all layers in the same chunk compete on an identical 1:1 score scale. */
void ergo_expert_cache_advance_prefill_epoch(ergo_expert_cache *cache,
                                             uint32_t           chunk_tokens);

/* Two-phase transactional prefill-to-decode cache warming plan for one layer.
 * expert_scores[e] is the recency-weighted token hit count for expert e in the
 * current prefill chunk (0.0 for unused experts). protect_mask[e] != 0 marks
 * resident experts of `layer` currently read by prefill hit_jobs so they are
 * never evicted. Writes ERGO_EXPERT_CACHE_NO_SLOT or the assigned destination
 * slot into out_admit_slot[e] for each uncached expert e in [0, experts_per_layer). */
bool ergo_expert_cache_plan_prefill_warm(ergo_expert_cache *cache,
                                         uint16_t           layer,
                                         const double      *expert_scores,
                                         uint16_t           expert_count,
                                         const uint8_t     *protect_mask,
                                         uint32_t          *out_admit_slot,
                                         char              *error,
                                         size_t             error_size);

bool ergo_expert_cache_commit(ergo_expert_cache *cache,
                              char              *error,
                              size_t             error_size);

void ergo_expert_cache_abort(ergo_expert_cache *cache);

bool ergo_expert_cache_reset(ergo_expert_cache *cache,
                             char              *error,
                             size_t             error_size);

uint32_t ergo_expert_cache_slot_count(const ergo_expert_cache *cache);
uint32_t ergo_expert_cache_layer_resident_count(const ergo_expert_cache *cache,
                                                uint16_t                 layer);
void ergo_expert_cache_get_stats(const ergo_expert_cache *cache,
                                 ergo_expert_cache_stats *stats);

const char *ergo_cache_policy_name(ergo_cache_policy policy);
bool ergo_cache_policy_parse(const char *text, ergo_cache_policy *out);

#ifdef __cplusplus
}
#endif

#endif

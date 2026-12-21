/*
 * Opt-in strictly bit-exact Residual R-Lens speculative NVMe prefetcher
 * ("Software Shortcut-MoE") for K3 / K3.1 Pro.
 *
 * Guarantees 0.000000 bit-identical outputs, exact LRU cache residency, and
 * unmodified MZG2 integrity checks:
 *   - Dedicated double-buffered 2-bank io_uring staging ring (`pf_ring`),
 *     completely disjoint from demand `staging_ring` and never mutating
 *     `k3_expert_cache` residency on false prefetches.
 *   - Overlapped Delta=1.0 `W_gate[L+1] @ S_POST_NORM` GEMV on `shared_stream`,
 *     with CPU candidate scoring + layout lookup pre-computed during layer L's
 *     demand I/O and zero-bubble NVMe tail backfill (`fire_at_inflight`).
 *   - Deterministic abstention on AttnRes-12 block boundaries (`l % 12 == 0`).
 */

static void ep_mark_link_desynced(k3_engine *engine);
static bool ep_query_follower_stats(k3_engine *engine,
                                    bool drain_pf,
                                    k3_tp_follower_stats *out,
                                    char *error,
                                    size_t error_size);

struct k3_rlens_state {
    k3_rlens_config      cfg;
    bool                 calib_loaded;
    k3_rlens_calib_table calib;
    k3_rlens_calib_accum *accum; /* allocated only in CALIB_R0 mode */

    k3_striped_io *ring;
    uint32_t       alloc_qd;     /* 1..K3_RLENS_MAX_QD; ring has 2 * alloc_qd slots */
    void          *host[2u * K3_RLENS_MAX_QD];
    void          *dev[2u * K3_RLENS_MAX_QD];
    struct iovec   iov[2u * K3_RLENS_MAX_QD];
    bool           slot_inflight[2u * K3_RLENS_MAX_QD];

    void       *norm_dev;
    float      *logits_host;
    void       *logits_dev;
    hipEvent_t  ev_hint;
    hipEvent_t  ev_d1;

    const void *router_weight_dev[K3_ENGINE_MOE_LAYERS];
    float       router_bias_host[K3_ENGINE_MOE_LAYERS][K3_ENGINE_EXPERTS];

    float cal_d05_tmp[K3_ENGINE_EXPERTS];
    float cal_d1_tmp[K3_ENGINE_EXPERTS];
    bool  cal_d1_valid;

    /* Pre-computed requests for layer L+1 prepared during layer L demand I/O */
    bool              prep_valid;
    uint32_t          prep_target_layer;
    uint32_t          prep_count;
    bool              prep_is_dsa;
    uint16_t          prep_slots[K3_RLENS_MAX_QD];
    uint16_t          prep_experts[K3_RLENS_MAX_QD];
    uint32_t          prep_bytes[K3_RLENS_MAX_QD];
    uint8_t           prep_issuer_rank[K3_RLENS_MAX_QD];
    k3_striped_io_req prep_reqs[K3_RLENS_MAX_QD];
    uint32_t          prep_r1_count;
    uint16_t          prep_r1_experts[K3_RLENS_R1_MAX_QD];
    uint32_t          prep_r1_bytes[K3_RLENS_R1_MAX_QD];
    uint8_t           prep_r1_issuer_rank[K3_RLENS_R1_MAX_QD];

    /* In-flight prefetch metadata awaiting consumption by target_layer */
    uint32_t pending_layer;
    uint32_t pending_count;
    bool     pending_is_dsa;
    uint16_t pending_slots[K3_RLENS_MAX_QD];
    uint16_t pending_experts[K3_RLENS_MAX_QD];
    uint32_t pending_bytes[K3_RLENS_MAX_QD];
    uint8_t  pending_issuer_rank[K3_RLENS_MAX_QD];
    uint32_t pending_r1_layer;
    uint32_t pending_r1_count;
    bool     pending_r1_is_dsa;
    uint16_t pending_r1_experts[K3_RLENS_R1_MAX_QD];
    uint32_t pending_r1_bytes[K3_RLENS_R1_MAX_QD];
    uint8_t  pending_r1_issuer_rank[K3_RLENS_R1_MAX_QD];
    double   pending_submit_s;
    uint16_t *parity_logits_host;

    k3_tp_follower_stats   flw_base;
    bool                   flw_base_valid;
    ergo_expert_cache_stats cache_base;
    bool                   cache_base_valid;

    bool                   env_managed;
    char                   env_mode_str[32];

    k3_rlens_stats stats;
};

static uint64_t rlens_fnv64_update(uint64_t h, const void *data, size_t nbytes) {
    if (h == 0u) h = UINT64_C(14695981039346656037);
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static double rlens_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void rlens_drain_all(k3_engine *engine) {
    if (!engine || !engine->rlens) return;
    k3_rlens_state *rl = engine->rlens;
    if (rl->ring) {
        k3_striped_io_drain_ignore(rl->ring);
    }
    for (uint32_t s = 0u; s < 2u * K3_RLENS_MAX_QD; s++) {
        rl->slot_inflight[s] = false;
    }
    rl->pending_layer = 0u;
    rl->pending_count = 0u;
    rl->pending_r1_layer = 0u;
    rl->pending_r1_count = 0u;
    rl->prep_valid = false;
    rl->prep_count = 0u;
    rl->prep_r1_count = 0u;
    rl->cal_d1_valid = false;
}

static void rlens_release_ring(k3_rlens_state *rl) {
    if (!rl) return;
    if (rl->ring) {
        k3_striped_io_drain_ignore(rl->ring);
        k3_striped_io_destroy(rl->ring);
        rl->ring = NULL;
    }
    for (uint32_t s = 0u; s < 2u * K3_RLENS_MAX_QD; s++) {
        if (rl->host[s]) (void)hipHostFree(rl->host[s]);
        rl->host[s] = NULL;
        rl->dev[s] = NULL;
        rl->slot_inflight[s] = false;
    }
    rl->alloc_qd = 0u;
}

static void rlens_destroy(k3_engine *engine) {
    if (!engine || !engine->rlens) return;
    k3_rlens_state *rl = engine->rlens;
    rlens_release_ring(rl);
    if (rl->norm_dev) (void)hipFree(rl->norm_dev);
    if (rl->logits_host) (void)hipHostFree(rl->logits_host);
    if (rl->ev_hint) (void)hipEventDestroy(rl->ev_hint);
    if (rl->ev_d1) (void)hipEventDestroy(rl->ev_d1);
    free(rl->parity_logits_host);
    free(rl->accum);
    free(rl);
    engine->rlens = NULL;
}

static bool rlens_ensure_base(k3_engine *engine, char *error, size_t error_size) {
    if (engine->rlens) return true;
    k3_rlens_state *rl = (k3_rlens_state *)calloc(1u, sizeof(*rl));
    if (!rl) {
        engine_error(error, error_size, "OOM allocating K3 R-Lens state");
        return false;
    }
    k3_rlens_calib_table_init_identity(&rl->calib);
    rl->cfg.mode = K3_RLENS_OFF;
    rl->cfg.qd = 2u;
    rl->cfg.tau_kda = 0.0f;
    rl->cfg.tau_dsa = 0.0f;
    rl->cfg.skip_attnres_boundary = true;
    rl->cfg.d05_layer1_fallback = false;
    rl->cfg.d05_boundary_tau = 100.0f;
    rl->cfg.fire_at_inflight = 0u;

    for (uint32_t m = 0u; m < K3_ENGINE_MOE_LAYERS; m++) {
        const uint32_t layer = m + 1u;
        const k3_static_weight *rw = required_layer_weight(
            engine, layer, "block_sparse_moe.gate.weight", error, error_size);
        const k3_static_weight *rb = required_layer_weight(
            engine, layer, "block_sparse_moe.gate.e_score_correction_bias", error, error_size);
        if (!rw || !rb) {
            free(rl);
            return false;
        }
        rl->router_weight_dev[m] = rw->data;
        if (hipMemcpy(rl->router_bias_host[m], rb->data,
                      (size_t)K3_ENGINE_EXPERTS * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            engine_error(error, error_size, "K3 R-Lens: copying router bias failed at layer %u", layer);
            free(rl);
            return false;
        }
    }

    hipError_t st = hipMalloc(&rl->norm_dev, (size_t)K3_ENGINE_HIDDEN * sizeof(uint16_t));
    if (st == hipSuccess) {
        st = hipHostMalloc((void **)&rl->logits_host,
                           (size_t)K3_ENGINE_EXPERTS * sizeof(float),
                           hipHostMallocMapped);
    }
    if (st == hipSuccess) {
        st = hipHostGetDevicePointer(&rl->logits_dev, rl->logits_host, 0);
    }
    if (st == hipSuccess) {
        st = hipEventCreateWithFlags(&rl->ev_hint, hipEventDisableTiming);
    }
    if (st == hipSuccess) {
        st = hipEventCreateWithFlags(&rl->ev_d1, hipEventDisableTiming);
    }
    if (st != hipSuccess) {
        engine_error(error, error_size, "K3 R-Lens: HIP aux alloc failed: %s", hipGetErrorString(st));
        engine->rlens = rl;
        rlens_destroy(engine);
        return false;
    }

    engine->rlens = rl;
    return true;
}

static bool rlens_ensure_ring(k3_engine *engine, uint32_t needed_qd, char *error, size_t error_size) {
    k3_rlens_state *rl = engine->rlens;
    if (needed_qd < 1u) needed_qd = 1u;
    if (needed_qd > K3_RLENS_MAX_QD) needed_qd = K3_RLENS_MAX_QD;
    if (rl->ring && rl->alloc_qd >= needed_qd) return true;

    rlens_release_ring(rl);
    const uint32_t total_slots = 2u * needed_qd;
    for (uint32_t s = 0u; s < total_slots; s++) {
        hipError_t st = hipHostMalloc(&rl->host[s], K3_ENGINE_STAGING_BYTES, hipHostMallocMapped);
        if (st == hipSuccess) {
            st = hipHostGetDevicePointer(&rl->dev[s], rl->host[s], 0);
        }
        if (st != hipSuccess || ((uintptr_t)rl->host[s] % 4096u) != 0u) {
            engine_error(error, error_size, "K3 R-Lens: staging slot %u failed: %s",
                         s, hipGetErrorString(st));
            rlens_release_ring(rl);
            return false;
        }
        rl->iov[s].iov_base = rl->host[s];
        rl->iov[s].iov_len = K3_ENGINE_STAGING_BYTES;
    }
    const bool dual_drive = k3_striped_io_is_dual(engine->staging_ring);
    if (!k3_striped_io_create(&rl->ring, rl->iov, (uint16_t)total_slots, dual_drive, error, error_size)) {
        rlens_release_ring(rl);
        return false;
    }
    rl->alloc_qd = needed_qd;
    return true;
}

static bool rlens_drain_bank(k3_rlens_state *rl, uint32_t bank, char *error, size_t error_size) {
    const uint32_t base = bank * rl->alloc_qd;
    const uint32_t total_slots = 2u * rl->alloc_qd;
    const double t0 = rlens_now_s();
    bool waited = false;
    for (;;) {
        bool any = false;
        for (uint32_t j = 0u; j < rl->alloc_qd; j++) {
            if (rl->slot_inflight[base + j]) { any = true; break; }
        }
        if (!any) {
            if (waited) rl->stats.pf_unmatched_drain_s += (rlens_now_s() - t0);
            return true;
        }
        if (k3_striped_io_inflight(rl->ring) == 0u) {
            for (uint32_t j = 0u; j < rl->alloc_qd; j++) rl->slot_inflight[base + j] = false;
            if (waited) rl->stats.pf_unmatched_drain_s += (rlens_now_s() - t0);
            return true;
        }
        waited = true;
        k3_striped_io_done comps[2u * K3_RLENS_MAX_QD];
        uint16_t got = 0u;
        if (!k3_striped_io_wait(rl->ring, comps, (uint16_t)total_slots, &got, error, error_size)) {
            return false;
        }
        for (uint16_t i = 0u; i < got; i++) {
            if (comps[i].slot < total_slots) rl->slot_inflight[comps[i].slot] = false;
        }
    }
}

static bool rlens_prepare_target(k3_engine *engine,
                                 uint32_t   target_layer,
                                 bool       is_d1,
                                 uint32_t   qd_override,
                                 float      tau_override,
                                 bool       use_tau_override,
                                 char      *error,
                                 size_t     error_size) {
    k3_rlens_state *rl = engine->rlens;
    const double t0 = rlens_now_s();
    const uint16_t target_cache_layer = (uint16_t)(target_layer - 1u);
    const uint32_t bank = target_layer & 1u;

    rl->prep_valid = false;
    rl->prep_count = 0u;
    rl->prep_r1_count = 0u;
    if (!rlens_drain_bank(rl, bank, error, error_size)) {
        return false;
    }

    uint8_t resident[K3_ENGINE_EXPERTS];
    memset(resident, 0, sizeof(resident));
    if (engine->ep_enabled && engine->ep_tiered_cache) {
        for (uint16_t eid = 0u; eid < K3_ENGINE_EXPERTS; eid++) {
            if (ergo_expert_cache_lookup(engine->ep_tiered_cache, target_cache_layer, eid) !=
                ERGO_EXPERT_CACHE_NO_SLOT) {
                resident[eid] = 1u;
            }
        }
    } else {
        uint16_t res_ids[K3_ENGINE_EXPERTS];
        uint16_t res_cnt = 0u;
        if (!k3_expert_cache_snapshot_layer(engine->cache_policy, target_cache_layer,
                                            res_ids, K3_ENGINE_EXPERTS, &res_cnt,
                                            error, error_size)) {
            return false;
        }
        for (uint16_t i = 0u; i < res_cnt; i++) {
            if (res_ids[i] < K3_ENGINE_EXPERTS) resident[res_ids[i]] = 1u;
        }
    }

    const bool target_is_dsa =
        (engine->model_profile.attention_by_layer[target_layer] == K31_ATTENTION_DSA);
    const bool use_calib = (rl->cfg.mode == K3_RLENS_R0_D05 || rl->cfg.mode == K3_RLENS_R0_D1);
    const float c = use_calib
                        ? (is_d1 ? rl->calib.c_d1[target_cache_layer]
                                 : rl->calib.c_d05[target_cache_layer])
                        : 1.0f;
    const float *beff = use_calib
                            ? (is_d1 ? rl->calib.b_d1[target_cache_layer]
                                     : rl->calib.b_d05[target_cache_layer])
                            : NULL;
    const float tau = use_tau_override ? tau_override
                                       : (target_is_dsa ? rl->cfg.tau_dsa : rl->cfg.tau_kda);
    uint32_t r0_qd = qd_override ? qd_override : rl->cfg.qd;
    if (r0_qd > rl->alloc_qd) r0_qd = rl->alloc_qd;
    uint32_t r1_qd = (qd_override == 0u && engine->ep_enabled &&
                      engine->ep_r1_has_mzg2 && engine->ep_r1_has_prefetch) ?
                         rl->cfg.r1_qd : 0u;
    if (r1_qd > K3_RLENS_R1_MAX_QD) r1_qd = K3_RLENS_R1_MAX_QD;
    uint32_t total_qd = r0_qd + r1_qd;
    if (total_qd > K3_RLENS_MAX_TOTAL_CANDS) total_qd = K3_RLENS_MAX_TOTAL_CANDS;

    uint16_t best_id[K3_RLENS_MAX_TOTAL_CANDS];
    const uint32_t n_cand = total_qd > 0u ?
        k3_rlens_select_candidates(
            rl->logits_host, c, beff, rl->router_bias_host[target_cache_layer],
            resident, total_qd, tau, best_id) : 0u;

    uint32_t n_sub = 0u;
    uint32_t n_r1 = 0u;
    bool prefer_r1 = (r0_qd == 0u) || (rl->cfg.r1_first && r1_qd > 0u);
    for (uint32_t j = 0u; j < n_cand; j++) {
        k3_engine_expert_layout lay;
        if (!find_expert_layout(engine, target_layer, best_id[j], &lay, error, error_size)) {
            return false;
        }
        bool send_r1 = false;
        if (lay.codec == K3_ENGINE_EXPERT_MZG2 && n_r1 < r1_qd) {
            if (prefer_r1 || n_sub >= r0_qd) {
                send_r1 = true;
            }
        }
        if (send_r1) {
            rl->prep_r1_experts[n_r1] = best_id[j];
            rl->prep_r1_bytes[n_r1] = lay.read_bytes;
            rl->prep_r1_issuer_rank[n_r1] = (uint8_t)j;
            n_r1++;
            if (n_sub < r0_qd) prefer_r1 = false;
        } else if (n_sub < r0_qd) {
            const uint16_t slot = (uint16_t)(bank * rl->alloc_qd + n_sub);
            rl->prep_reqs[n_sub].fd0 = lay.read_fd;
            rl->prep_reqs[n_sub].fd1 = lay.mirror_fd;
            rl->prep_reqs[n_sub].offset = lay.read_offset;
            rl->prep_reqs[n_sub].bytes = lay.read_bytes;
            rl->prep_reqs[n_sub].min_bytes = (uint32_t)expert_required_read_bytes(&lay);
            rl->prep_reqs[n_sub].split_bytes = lay.split_bytes;
            rl->prep_reqs[n_sub].slot = slot;
            rl->prep_reqs[n_sub].user_data = ((uint64_t)target_layer << 8) | (uint64_t)slot;

            rl->prep_slots[n_sub] = slot;
            rl->prep_experts[n_sub] = best_id[j];
            rl->prep_bytes[n_sub] = lay.read_bytes;
            rl->prep_issuer_rank[n_sub] = (uint8_t)j;
            n_sub++;
            if (n_r1 < r1_qd) prefer_r1 = true;
        }
    }

    rl->prep_valid = true;
    rl->prep_target_layer = target_layer;
    rl->prep_count = n_sub;
    rl->prep_r1_count = n_r1;
    rl->prep_is_dsa = target_is_dsa;
    rl->stats.pf_submit_s += (rlens_now_s() - t0);
    return true;
}

static bool rlens_submit_prepared(k3_engine *engine, char *error, size_t error_size) {
    k3_rlens_state *rl = engine->rlens;
    if (!rl || !rl->prep_valid) return true;
    const double t0 = rlens_now_s();
    const uint32_t n_sub = rl->prep_count;
    const uint32_t n_r1 = rl->prep_r1_count;
    const uint32_t target_layer = rl->prep_target_layer;
    const bool is_dsa = rl->prep_is_dsa;
    rl->prep_valid = false;
    rl->prep_count = 0u;
    rl->prep_r1_count = 0u;

    if (n_sub == 0u) {
        rl->pending_layer = 0u;
        rl->pending_count = 0u;
    } else {
        if (!k3_striped_io_submit_batch(rl->ring, rl->prep_reqs, (uint16_t)n_sub, error, error_size)) {
            return false;
        }
        for (uint32_t j = 0u; j < n_sub; j++) {
            const uint16_t slot = rl->prep_slots[j];
            const uint8_t ir = rl->prep_issuer_rank[j];
            rl->slot_inflight[slot] = true;
            rl->pending_slots[j] = slot;
            rl->pending_experts[j] = rl->prep_experts[j];
            rl->pending_bytes[j] = rl->prep_bytes[j];
            rl->pending_issuer_rank[j] = ir;
            rl->stats.pf_submitted++;
            rl->stats.r0_pf_submitted++;
            if (ir < 3u) rl->stats.pf_rank_submitted[ir]++;
            rl->stats.pf_total_bytes += rl->prep_bytes[j];
            rl->stats.r0_pf_total_bytes += rl->prep_bytes[j];
            if (is_dsa) rl->stats.pf_dsa_submitted++;
            else rl->stats.pf_kda_submitted++;
        }
        rl->pending_layer = target_layer;
        rl->pending_count = n_sub;
        rl->pending_is_dsa = is_dsa;
    }

    if (n_r1 == 0u || !engine->ep_enabled || !engine->ep_r1_has_prefetch ||
        engine->ep_link_desynced) {
        rl->pending_r1_layer = 0u;
        rl->pending_r1_count = 0u;
    } else {
        k3_tp_msg_hdr hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.cmd = K3_TP_CMD_MOE_PREFETCH;
        hdr.flags = n_r1;
        hdr.arg0 = target_layer;
        hdr.arg1 = (uint32_t)rl->prep_r1_experts[0];
        if (n_r1 >= 2u) {
            hdr.arg1 |= ((uint32_t)rl->prep_r1_experts[1] << 16u);
        }
        if (!k3_tp_send_all(engine->ep_conn.fd0, &hdr, sizeof(hdr), error, error_size)) {
            ep_mark_link_desynced(engine);
            rl->pending_r1_layer = 0u;
            rl->pending_r1_count = 0u;
            return false;
        }
        for (uint32_t j = 0u; j < n_r1; j++) {
            const uint8_t ir = rl->prep_r1_issuer_rank[j];
            rl->pending_r1_experts[j] = rl->prep_r1_experts[j];
            rl->pending_r1_bytes[j] = rl->prep_r1_bytes[j];
            rl->pending_r1_issuer_rank[j] = ir;
            rl->stats.pf_submitted++;
            rl->stats.r1_pf_submitted++;
            if (ir < 3u) rl->stats.pf_rank_submitted[ir]++;
            rl->stats.pf_total_bytes += rl->prep_r1_bytes[j];
            rl->stats.r1_pf_total_bytes += rl->prep_r1_bytes[j];
            if (is_dsa) rl->stats.pf_dsa_submitted++;
            else rl->stats.pf_kda_submitted++;
        }
        rl->pending_r1_layer = target_layer;
        rl->pending_r1_count = n_r1;
        rl->pending_r1_is_dsa = is_dsa;
    }

    if (n_sub > 0u || n_r1 > 0u) {
        rl->pending_submit_s = rlens_now_s();
        rl->stats.pf_submit_s += (rl->pending_submit_s - t0);
    }
    return true;
}

extern "C" bool k3_engine_rlens_configure(k3_engine             *engine,
                                          const k3_rlens_config *cfg,
                                          char                  *error,
                                          size_t                 error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !cfg) {
        engine_error(error, error_size, "invalid k3_engine_rlens_configure arguments");
        return false;
    }
    if (!rlens_ensure_base(engine, error, error_size)) return false;
    rlens_drain_all(engine);
    k3_rlens_state *rl = engine->rlens;

    k3_rlens_config norm = *cfg;
    if (norm.r1_qd > K3_RLENS_R1_MAX_QD) norm.r1_qd = K3_RLENS_R1_MAX_QD;
    if (norm.qd == 0u && norm.r1_qd == 0u) norm.qd = 1u;
    if (norm.qd > K3_RLENS_MAX_QD) norm.qd = K3_RLENS_MAX_QD;
    if (norm.fire_at_inflight > 3u) norm.fire_at_inflight = 3u;

    if (norm.mode == K3_RLENS_R0_D05 || norm.mode == K3_RLENS_R0_D1) {
        if (!rl->calib_loaded) {
            engine_error(error, error_size,
                         "K3 R-Lens r=0 mode requires k3_engine_rlens_load_calib() first");
            return false;
        }
    }
    if (norm.mode == K3_RLENS_B1A_D05 || norm.mode == K3_RLENS_R0_D05 ||
        norm.mode == K3_RLENS_R0_D1 || norm.mode == K3_RLENS_B1B_D1) {
        const uint32_t ring_qd = norm.qd > 0u ? norm.qd : 1u;
        if (!rlens_ensure_ring(engine, ring_qd, error, error_size)) {
            return false;
        }
    }
    if (norm.parity_hash && !rl->parity_logits_host) {
        rl->parity_logits_host = (uint16_t *)malloc((size_t)K3_ENGINE_VOCAB * sizeof(uint16_t));
        if (!rl->parity_logits_host) {
            engine_error(error, error_size, "OOM allocating parity logits buffer");
            return false;
        }
    }
    if (norm.mode == K3_RLENS_CALIB_R0) {
        if (!rl->accum) {
            rl->accum = (k3_rlens_calib_accum *)calloc(1u, sizeof(*rl->accum));
            if (!rl->accum) {
                engine_error(error, error_size, "OOM allocating K3 R-Lens calib accumulator");
                return false;
            }
        }
        k3_rlens_calib_accum_reset(rl->accum);
        rl->cal_d1_valid = false;
    }

    rl->cfg = norm;
    rl->env_managed = false;
    return true;
}

extern "C" bool k3_engine_rlens_load_calib(k3_engine  *engine,
                                           const char *path,
                                           char       *error,
                                           size_t      error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !path) {
        engine_error(error, error_size, "invalid k3_engine_rlens_load_calib arguments");
        return false;
    }
    if (!rlens_ensure_base(engine, error, error_size)) return false;
    if (!k3_rlens_calib_load(&engine->rlens->calib, path, error, error_size)) {
        return false;
    }
    engine->rlens->calib_loaded = true;
    return true;
}

extern "C" bool k3_engine_rlens_save_calib(k3_engine  *engine,
                                           const char *path,
                                           char       *error,
                                           size_t      error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !engine->rlens || !engine->rlens->accum || !path) {
        engine_error(error, error_size, "K3 R-Lens calibration has not been collected");
        return false;
    }
    k3_rlens_state *rl = engine->rlens;
    k3_rlens_calib_finalize(rl->accum, &rl->calib);
    rl->calib_loaded = true;
    if (!k3_rlens_calib_save(&rl->calib, path, error, error_size)) {
        return false;
    }
    double sk05 = 0.0, sd05 = 0.0, sb05 = 0.0, sk1 = 0.0, sd1 = 0.0, sb1 = 0.0;
    int nk05 = 0, nd05 = 0, nb05 = 0, nk1 = 0, nd1 = 0, nb1 = 0;
    for (uint32_t m = 0u; m < K3_ENGINE_MOE_LAYERS; m++) {
        const uint32_t layer = m + 1u;
        const bool bnd = (layer % 12u == 0u);
        const bool dsa = (engine->model_profile.attention_by_layer[layer] == K31_ATTENTION_DSA);
        if (bnd) { sb05 += rl->calib.c_d05[m]; nb05++; }
        else if (dsa) { sd05 += rl->calib.c_d05[m]; nd05++; }
        else { sk05 += rl->calib.c_d05[m]; nk05++; }
        if (m >= 1u) {
            if (bnd) { sb1 += rl->calib.c_d1[m]; nb1++; }
            else if (dsa) { sd1 += rl->calib.c_d1[m]; nd1++; }
            else { sk1 += rl->calib.c_d1[m]; nk1++; }
        }
    }
    fprintf(stderr,
            "[RLENS-CALIB] Saved %s (N_d05=%llu, N_d1=%llu) | mean c_d05: KDA=%.3f DSA=%.3f AR-bnd=%.3f | mean c_d1: KDA=%.3f DSA=%.3f AR-bnd=%.3f\n",
            path, (unsigned long long)rl->accum->n[0][0], (unsigned long long)rl->accum->n[1][1],
            sk05 / (nk05 ? nk05 : 1), sd05 / (nd05 ? nd05 : 1), sb05 / (nb05 ? nb05 : 1),
            sk1 / (nk1 ? nk1 : 1), sd1 / (nd1 ? nd1 : 1), sb1 / (nb1 ? nb1 : 1));
    return true;
}

static void rlens_populate_cache_deltas(const k3_engine *engine, k3_rlens_stats *stats) {
    if (!engine || !engine->rlens || !stats) return;
    const k3_rlens_state *rl = engine->rlens;
    stats->r1_pf_negotiated = (engine->ep_enabled && engine->ep_r1_has_prefetch) ? 1u : 0u;
    if (engine->ep_enabled && engine->ep_tiered_cache && rl->cache_base_valid) {
        ergo_expert_cache_stats cur;
        ergo_expert_cache_get_stats(engine->ep_tiered_cache, &cur);
        stats->cache_admissions = cur.admissions - rl->cache_base.admissions;
        stats->cache_evictions = cur.evictions - rl->cache_base.evictions;
        stats->cache_filtered_misses = cur.filtered_misses - rl->cache_base.filtered_misses;
        stats->cache_evictions_prefill_victim =
            cur.evictions_prefill_victim - rl->cache_base.evictions_prefill_victim;
        stats->cache_filtered_prefill_victim =
            cur.filtered_prefill_victim - rl->cache_base.filtered_prefill_victim;
        stats->cache_filtered_victim_age_sum =
            cur.filtered_victim_age_sum - rl->cache_base.filtered_victim_age_sum;
    }
}

extern "C" void k3_engine_rlens_reset_stats(k3_engine *engine) {
    if (!engine || !engine->rlens) return;
    k3_rlens_state *rl = engine->rlens;
    rlens_drain_all(engine);
    memset(&rl->stats, 0, sizeof(rl->stats));
    rl->stats.r1_pf_negotiated = (engine->ep_enabled && engine->ep_r1_has_prefetch) ? 1u : 0u;
    rl->cache_base_valid = false;
    if (engine->ep_enabled && engine->ep_tiered_cache) {
        ergo_expert_cache_get_stats(engine->ep_tiered_cache, &rl->cache_base);
        rl->cache_base_valid = true;
    }
    rl->flw_base_valid = false;
    if (engine->ep_enabled && engine->ep_r1_has_stats && !engine->ep_link_desynced) {
        char dummy[128];
        if (ep_query_follower_stats(engine, true, &rl->flw_base, dummy, sizeof(dummy))) {
            rl->flw_base_valid = true;
        }
    }
}

extern "C" bool k3_engine_rlens_sync_ep_stats(k3_engine *engine, char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !engine->rlens) return true;
    k3_rlens_state *rl = engine->rlens;
    rlens_drain_all(engine);
    rlens_populate_cache_deltas(engine, &rl->stats);
    if (!engine->ep_enabled || !engine->ep_r1_has_stats || !rl->flw_base_valid) {
        return true;
    }
    k3_tp_follower_stats cur;
    if (!ep_query_follower_stats(engine, true, &cur, error, error_size)) {
        return false;
    }
    rl->stats.r1_stats_available = 1u;
    rl->stats.r1_flw_demand_reads = cur.local_nvme_reads - rl->flw_base.local_nvme_reads;
    rl->stats.r1_flw_demand_bytes = cur.demand_read_bytes - rl->flw_base.demand_read_bytes;
    rl->stats.r1_flw_l2_hits = cur.l2_hit_execs - rl->flw_base.l2_hit_execs;
    rl->stats.r1_flw_pf_submitted = cur.pf_submitted - rl->flw_base.pf_submitted;
    rl->stats.r1_flw_pf_matched = cur.pf_matched - rl->flw_base.pf_matched;
    rl->stats.r1_flw_pf_ready_at_first_check =
        cur.pf_ready_at_first_check - rl->flw_base.pf_ready_at_first_check;
    rl->stats.r1_flw_pf_wait_count = cur.pf_wait_count - rl->flw_base.pf_wait_count;
    rl->stats.r1_flw_pf_wait_s = (double)(cur.pf_wait_ns - rl->flw_base.pf_wait_ns) * 1e-9;
    rl->stats.r1_flw_pf_drain_s = (double)(cur.pf_drain_ns - rl->flw_base.pf_drain_ns) * 1e-9;
    rl->stats.r1_flw_pf_read_bytes = cur.pf_read_bytes - rl->flw_base.pf_read_bytes;
    rl->stats.r1_flw_pf_matched_bytes = cur.pf_matched_bytes - rl->flw_base.pf_matched_bytes;
    rl->stats.r1_flw_pf_false_bytes = cur.pf_false_bytes - rl->flw_base.pf_false_bytes;
    return true;
}

extern "C" void k3_engine_rlens_get_stats(const k3_engine *engine, k3_rlens_stats *stats) {
    if (!stats) return;
    memset(stats, 0, sizeof(*stats));
    if (!engine || !engine->rlens) return;
    *stats = engine->rlens->stats;
    rlens_populate_cache_deltas(engine, stats);
}

extern "C" void k3_engine_rlens_get_config(const k3_engine *engine, k3_rlens_config *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!engine || !engine->rlens) return;
    *out = engine->rlens->cfg;
}

extern "C" const char *k3_engine_rlens_get_env_mode(const k3_engine *engine) {
    if (!engine || !engine->rlens || !engine->rlens->env_managed) return "";
    return engine->rlens->env_mode_str;
}

extern "C" bool k3_engine_ep_r1_has_prefetch(const k3_engine *engine) {
    return engine != NULL && engine->ep_enabled && engine->ep_r1_has_prefetch;
}

extern "C" bool k3_engine_ep_r1_has_stats(const k3_engine *engine) {
    return engine != NULL && engine->ep_enabled && engine->ep_r1_has_stats;
}

extern "C" void k3_engine_ep_force_desync_for_test(k3_engine *engine) {
    ep_mark_link_desynced(engine);
}

static const char *rlens_mode_name(k3_rlens_mode mode) {
    switch (mode) {
        case K3_RLENS_OFF:      return "off";
        case K3_RLENS_CALIB_R0: return "calib_r0";
        case K3_RLENS_B1A_D05:  return "b1a_d05";
        case K3_RLENS_R0_D05:   return "r0_d05";
        case K3_RLENS_R0_D1:    return "r0_d1";
        case K3_RLENS_B1B_D1:   return "b1b_d1";
        default:                return "unknown";
    }
}

static void rlens_log_effective(const k3_engine *engine,
                                const char      *tag,
                                const char      *reason) {
    const k3_rlens_config *c = (engine && engine->rlens) ? &engine->rlens->cfg : NULL;
    const k3_rlens_mode mode = c ? c->mode : K3_RLENS_OFF;
    const uint32_t qd = c ? c->qd : 0u;
    const uint32_t r1_qd = c ? c->r1_qd : 0u;
    const uint32_t eff_r1_qd =
        (mode != K3_RLENS_OFF && engine && engine->ep_enabled &&
         engine->ep_r1_has_mzg2 && engine->ep_r1_has_prefetch) ? r1_qd : 0u;
    fprintf(stderr,
            "[k3-rlens] effective%s: mode=%s qd=%u r1_qd=%u (eff_r1_qd=%u) "
            "tau_kda=%.3f tau_dsa=%.3f r1_first=%u fire=%u ep=%u "
            "r1_pf_neg=%u r1_stats_neg=%u dlfu_hl=%.1f reason=%s\n",
            tag ? tag : "",
            rlens_mode_name(mode),
            qd, r1_qd, eff_r1_qd,
            c ? c->tau_kda : 0.0f,
            c ? c->tau_dsa : 0.0f,
            c ? (unsigned)c->r1_first : 0u,
            c ? c->fire_at_inflight : 0u,
            engine ? (unsigned)engine->ep_enabled : 0u,
            engine ? (unsigned)engine->ep_r1_has_prefetch : 0u,
            engine ? (unsigned)engine->ep_r1_has_stats : 0u,
            (engine && engine->ep_enabled) ? engine->ep_default_dlfu_hl : 0.0,
            reason ? reason : "ok");
}

static bool rlens_apply_env_policy(k3_engine  *engine,
                                   const char *mode_override,
                                   bool        is_reconnect,
                                   char       *error,
                                   size_t      error_size) {
    /* Copy requested mode into an independent stack buffer so reconnect calls
     * passing rl->env_mode_str never alias the snprintf destination (C99 UB). */
    char req_mode[32];
    req_mode[0] = '\0';
    const char *raw_mode = mode_override ? mode_override : getenv("MOONSHINE_RLENS_PREFETCH");
    if (raw_mode && raw_mode[0]) {
        snprintf(req_mode, sizeof(req_mode), "%s", raw_mode);
    }

    k3_rlens_env_inputs in;
    memset(&in, 0, sizeof(in));
    in.mode_env = req_mode[0] ? req_mode : NULL;
    in.qd_env = getenv("MOONSHINE_RLENS_QD");
    in.r1_qd_env = getenv("MOONSHINE_RLENS_R1_QD");
    in.tau_env = getenv("MOONSHINE_RLENS_TAU");
    in.tau_kda_env = getenv("MOONSHINE_RLENS_TAU_KDA");
    in.tau_dsa_env = getenv("MOONSHINE_RLENS_TAU_DSA");
    in.fire_env = getenv("MOONSHINE_RLENS_FIRE_INFLIGHT");
    in.l1_env = getenv("MOONSHINE_RLENS_L1_D05");
    in.btau_env = getenv("MOONSHINE_RLENS_BTAU");
    in.r1_first_env = getenv("MOONSHINE_RLENS_R1_FIRST");
    in.ep_enabled = engine->ep_enabled;
    in.ep_r1_has_mzg2 = engine->ep_r1_has_mzg2;
    in.ep_r1_has_prefetch = engine->ep_r1_has_prefetch;

    k3_rlens_env_selection sel;
    if (!k3_rlens_resolve_env_policy(&in, &sel, error, error_size)) {
        return false;
    }
    if (!in.mode_env || !in.mode_env[0] ||
        strcmp(in.mode_env, "off") == 0 || strcmp(in.mode_env, "0") == 0) {
        return true;
    }

    const char *calib_env = getenv("MOONSHINE_RLENS_CALIB");
    if (sel.needs_calib) {
        if (!engine->rlens || !engine->rlens->calib_loaded) {
            if (!calib_env || !calib_env[0]) {
                engine_error(error, error_size,
                             "MOONSHINE_RLENS_PREFETCH=%s requires MOONSHINE_RLENS_CALIB=<path>",
                             in.mode_env);
                return false;
            }
            if (!k3_engine_rlens_load_calib(engine, calib_env, error, error_size)) {
                return false;
            }
        }
    } else if (calib_env && calib_env[0] &&
               (!engine->rlens || !engine->rlens->calib_loaded)) {
        /* Load optional calib if present even when downgraded to OFF. */
        char dummy[128];
        (void)k3_engine_rlens_load_calib(engine, calib_env, dummy, sizeof(dummy));
    }

    k3_rlens_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mode = (k3_rlens_mode)sel.mode_id;
    cfg.qd = sel.qd;
    cfg.r1_qd = sel.r1_qd;
    cfg.tau_kda = sel.tau_kda;
    cfg.tau_dsa = sel.tau_dsa;
    cfg.skip_attnres_boundary = sel.skip_attnres_boundary;
    cfg.d05_layer1_fallback = sel.d05_layer1_fallback;
    cfg.d05_boundary_tau = sel.d05_boundary_tau;
    cfg.fire_at_inflight = sel.fire_at_inflight;
    cfg.r1_first = sel.r1_first;
    if (engine->rlens) {
        cfg.parity_hash = engine->rlens->cfg.parity_hash;
    }

    if (!k3_engine_rlens_configure(engine, &cfg, error, error_size)) {
        return false;
    }
    engine->rlens->env_managed = true;
    snprintf(engine->rlens->env_mode_str, sizeof(engine->rlens->env_mode_str),
             "%s", req_mode);
    rlens_log_effective(engine, is_reconnect ? " (reconnect)" : "", sel.reason);
    return true;
}

static void rlens_on_ep_reconnect(k3_engine *engine) {
    if (!engine || !engine->rlens) return;
    k3_rlens_state *rl = engine->rlens;
    rlens_drain_all(engine);
    rl->flw_base_valid = false;
    if (rl->env_managed) {
        char err[256] = {0};
        char saved_mode[32];
        saved_mode[0] = '\0';
        if (rl->env_mode_str[0]) {
            snprintf(saved_mode, sizeof(saved_mode), "%s", rl->env_mode_str);
        }
        if (!rlens_apply_env_policy(engine, saved_mode[0] ? saved_mode : NULL,
                                    true, err, sizeof(err))) {
            rl->cfg.mode = K3_RLENS_OFF;
            rl->cfg.r1_qd = 0u;
            rlens_log_effective(engine, " (reconnect)", "reselect_failed_off");
        }
        return;
    }
    if (rl->cfg.mode != K3_RLENS_OFF && rl->cfg.r1_qd > 0u &&
        (!engine->ep_r1_has_mzg2 || !engine->ep_r1_has_prefetch)) {
        /* Fail safe to OFF when an explicitly configured split policy loses
         * peer R1 prefetch capability on reconnect. */
        rl->cfg.mode = K3_RLENS_OFF;
        rl->cfg.r1_qd = 0u;
        rlens_log_effective(engine, " (reconnect)", "peer_lacks_r1_prefetch");
    } else if (rl->cfg.mode != K3_RLENS_OFF) {
        rlens_log_effective(engine, " (reconnect)", "retained");
    }
}

/* Optional opt-in activation via MOONSHINE_RLENS_PREFETCH environment variable. */
static bool rlens_init_from_env(k3_engine *engine, char *error, size_t error_size) {
    return rlens_apply_env_policy(engine, NULL, false, error, error_size);
}

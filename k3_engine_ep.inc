/*
 * Opt-in distributed EP=2 (Exclusive 2-tier L1+L2 global DLFU expert cache +
 * dual/quad-NVMe MZG2 streaming over dual-link USB4 TCP) for K3 / K3.1 Pro.
 *
 * Activated when MOONSHINE_EP_PEER0 is set (e.g. "10.10.1.2:51820"), with
 * optional MOONSHINE_EP_PEER1 (e.g. "10.10.2.2:51821") for async L2 demotions.
 * When MOONSHINE_EP_PEER0 is unset, single-node K3 / K3.1 Pro runs unchanged.
 */

static void ep_drain_fill_acks(k3_engine *engine)
{
    if (!engine->ep_enabled || engine->ep_conn.fd1 < 0) return;
    char dummy[128];
    while (engine->ep_pending_fills > 0u) {
        k3_tp_fill_ack ack;
        int rc = k3_tp_try_recv_all(engine->ep_conn.fd1, &ack, sizeof(ack),
                                    dummy, sizeof(dummy));
        if (rc <= 0) break;
        engine->ep_pending_fills--;
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (engine->ep_fill_slots[i].active &&
                engine->ep_fill_slots[i].seq == ack.seq) {
                if (ack.status == 0u) {
                    ergo_expert_cache_complete_remote_fill(
                        engine->ep_tiered_cache,
                        engine->ep_fill_slots[i].remote_slot,
                        engine->ep_fill_slots[i].layer,
                        engine->ep_fill_slots[i].expert_id);
                } else {
                    ergo_expert_cache_cancel_remote_fill(
                        engine->ep_tiered_cache,
                        engine->ep_fill_slots[i].remote_slot);
                }
                engine->ep_fill_slots[i].active = false;
                break;
            }
        }
    }
}

static double ep_now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ep_mark_link_desynced(k3_engine *engine)
{
    if (!engine || !engine->ep_enabled) return;
    engine->ep_link_desynced = true;
    if (engine->ep_conn.fd0 >= 0) {
        (void)shutdown(engine->ep_conn.fd0, SHUT_RDWR);
    }
    if (engine->ep_conn.fd1 >= 0) {
        (void)shutdown(engine->ep_conn.fd1, SHUT_RDWR);
    }
}

static void ep_build_handshake(const k3_engine *engine, k3_tp_handshake *out)
{
    memset(out, 0, sizeof(*out));
    out->magic = K3_TP_MAGIC;
    out->version = K3_TP_VERSION;
    out->role = 0u;
    out->moe_layers = K3_ENGINE_MOE_LAYERS;
    out->experts_per_layer = K3_ENGINE_EXPERTS;
    out->top_k = K3_ENGINE_TOP_K;
    out->latent_dim = K3_ENGINE_LATENT;
    out->expert_hidden = K3_ENGINE_EXPERT_HIDDEN;
    out->expert_bytes = K3_ENGINE_EXPERT_BYTES;
    out->has_link1 = (engine->ep_conn.fd1 >= 0) ? 1u : 0u;
    out->max_prefill_tokens = 8192u;
    out->max_prefill_rows = 1024u * K3_ENGINE_TOP_K;
    out->capabilities =
        K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT |
        K3_TP_CAP_R1_PREFETCH | K3_TP_CAP_STATS;
    out->model_layout_crc64 = engine->model_layout_crc64;
}

static bool ep_query_follower_stats(k3_engine *engine,
                                    bool drain_pf,
                                    k3_tp_follower_stats *out,
                                    char *error,
                                    size_t error_size)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!engine || !engine->ep_enabled || !engine->ep_r1_has_stats ||
        engine->ep_link_desynced || engine->ep_conn.fd0 < 0 || !out) {
        return false;
    }
    k3_tp_msg_hdr mh;
    memset(&mh, 0, sizeof(mh));
    mh.cmd = K3_TP_CMD_STATS;
    mh.flags = drain_pf ? K3_TP_STATS_FLAG_DRAIN_PF : 0u;
    if (!k3_tp_send_all(engine->ep_conn.fd0, &mh, sizeof(mh), error, error_size) ||
        !k3_tp_recv_all(engine->ep_conn.fd0, out, sizeof(*out), error, error_size)) {
        ep_mark_link_desynced(engine);
        return false;
    }
    return true;
}

static bool ep_reconnect(k3_engine *engine, char *error, size_t error_size)
{
    if (!engine || !engine->ep_enabled) return true;
    k3_tp_conn_close(&engine->ep_conn);
    k3_tp_conn_init(&engine->ep_conn);
    engine->ep_pending_fills = 0u;
    memset(engine->ep_fill_slots, 0, sizeof(engine->ep_fill_slots));

    if (!k3_tp_connect(&engine->ep_conn,
                       engine->ep_peer0_host, engine->ep_peer0_port,
                       engine->ep_has_peer1 ? engine->ep_peer1_host : NULL,
                       engine->ep_has_peer1 ? engine->ep_peer1_port : 0u,
                       15000u, error, error_size)) {
        engine->ep_link_desynced = true;
        return false;
    }

    k3_tp_handshake local_hs;
    ep_build_handshake(engine, &local_hs);
    k3_tp_handshake peer_hs;
    if (!k3_tp_do_handshake(&engine->ep_conn, &local_hs, &peer_hs, error, error_size)) {
        k3_tp_conn_close(&engine->ep_conn);
        engine->ep_link_desynced = true;
        return false;
    }
    if (peer_hs.r1_total_slots < engine->ep_remote_slots ||
        (engine->ep_r1_has_mzg2 && peer_hs.r1_has_mzg2 == 0u)) {
        k3_tp_conn_close(&engine->ep_conn);
        engine->ep_link_desynced = true;
        engine_error(error, error_size,
                     "EP=2 reconnect peer capability regressed (slots=%u<%u mzg2=%u)",
                     peer_hs.r1_total_slots, engine->ep_remote_slots, peer_hs.r1_has_mzg2);
        return false;
    }
    const uint32_t neg_tokens =
        peer_hs.max_prefill_tokens < local_hs.max_prefill_tokens ?
            peer_hs.max_prefill_tokens : local_hs.max_prefill_tokens;
    const uint32_t neg_rows =
        peer_hs.max_prefill_rows < local_hs.max_prefill_rows ?
            peer_hs.max_prefill_rows : local_hs.max_prefill_rows;
    engine->ep_max_prefill_tokens = neg_tokens;
    engine->ep_max_prefill_rows = neg_rows;
    engine->ep_r1_has_prefetch =
        (peer_hs.capabilities & K3_TP_CAP_R1_PREFETCH) != 0u;
    engine->ep_r1_has_stats =
        (peer_hs.capabilities & K3_TP_CAP_STATS) != 0u;
    engine->ep_link_desynced = false;
    fprintf(stderr, "[k3-ep2] reconnected to %s:%u after prior link desync "
                    "(max_tok=%u max_rows=%u r1_pf=%u r1_stats=%u)\n",
            engine->ep_peer0_host, (unsigned)engine->ep_peer0_port,
            engine->ep_max_prefill_tokens, engine->ep_max_prefill_rows,
            (unsigned)engine->ep_r1_has_prefetch, (unsigned)engine->ep_r1_has_stats);
    rlens_on_ep_reconnect(engine);
    return true;
}

static void ep_destroy(k3_engine *engine)
{
    if (!engine) return;
    if (engine->k3_profile && engine->prof_decode_layers > 0u) {
        const double tokens = (double)engine->prof_decode_layers / (double)K3_ENGINE_MOE_LAYERS;
        const double total_s = engine->prof_attn_router_s + engine->prof_rdown_s +
                               engine->prof_r0_io_s + engine->prof_r1_wire_s +
                               engine->prof_exp_sync_s + engine->prof_tail_s;
        fprintf(stderr,
                "[k3-profile] tokens=%.1f total_moe_layers=%.3fs (%.1f ms/tok): "
                "attn+router=%.3fs (%.1f ms) rdown=%.3fs (%.1f ms) "
                "r0_io=%.3fs (%.1f ms) r1_wire=%.3fs (%.1f ms) "
                "exp_sync=%.3fs (%.1f ms) tail=%.3fs (%.1f ms)\n"
                "[k3-profile] decode experts: r0_hits=%llu r1_hits=%llu r0_miss=%llu r1_miss=%llu | "
                "prefill: r0_stream=%.3fs r1_wire=%.3fs\n",
                tokens, total_s, (total_s / tokens) * 1000.0,
                engine->prof_attn_router_s, (engine->prof_attn_router_s / tokens) * 1000.0,
                engine->prof_rdown_s, (engine->prof_rdown_s / tokens) * 1000.0,
                engine->prof_r0_io_s, (engine->prof_r0_io_s / tokens) * 1000.0,
                engine->prof_r1_wire_s, (engine->prof_r1_wire_s / tokens) * 1000.0,
                engine->prof_exp_sync_s, (engine->prof_exp_sync_s / tokens) * 1000.0,
                engine->prof_tail_s, (engine->prof_tail_s / tokens) * 1000.0,
                (unsigned long long)engine->prof_r0_hits,
                (unsigned long long)engine->prof_r1_hits,
                (unsigned long long)engine->prof_r0_misses,
                (unsigned long long)engine->prof_r1_misses,
                engine->prof_prefill_r0_s, engine->prof_prefill_r1_wire_s);
    }
    if (engine->ep_enabled) {
        if (!engine->ep_link_desynced) {
            char dummy[128];
            if (engine->ep_conn.fd1 >= 0) {
                k3_tp_fill_hdr fh;
                memset(&fh, 0, sizeof(fh));
                fh.cmd = K3_TP_FILL_SHUTDOWN;
                (void)k3_tp_send_all(engine->ep_conn.fd1, &fh, sizeof(fh),
                                     dummy, sizeof(dummy));
            }
            if (engine->ep_conn.fd0 >= 0) {
                k3_tp_msg_hdr mh;
                memset(&mh, 0, sizeof(mh));
                mh.cmd = K3_TP_CMD_SHUTDOWN;
                (void)k3_tp_send_all(engine->ep_conn.fd0, &mh, sizeof(mh),
                                     dummy, sizeof(dummy));
            }
        }
        k3_tp_conn_close(&engine->ep_conn);
    }
    ergo_expert_cache_destroy(engine->ep_tiered_cache);
    engine->ep_tiered_cache = NULL;
    if (engine->ep_latent_host) {
        (void)hipHostFree(engine->ep_latent_host);
        engine->ep_latent_host = NULL;
    }
    if (engine->ep_out_host) {
        (void)hipHostFree(engine->ep_out_host);
        engine->ep_out_host = NULL;
        engine->ep_out_dev = NULL;
    }
    if (engine->ep_out_ids_host) {
        (void)hipHostFree(engine->ep_out_ids_host);
        engine->ep_out_ids_host = NULL;
        engine->ep_out_ids_dev = NULL;
    }
    free(engine->ep_row_ids_host);
    engine->ep_row_ids_host = NULL;
    if (engine->ep_demote_host) {
        (void)hipHostFree(engine->ep_demote_host);
        engine->ep_demote_host = NULL;
    }
    engine->ep_enabled = false;
}

static bool ep_init_optional(k3_engine *engine,
                             uint16_t local_slots_per_layer,
                             char *error,
                             size_t error_size)
{
    k3_tp_conn_init(&engine->ep_conn);
    {
        const char *prof = getenv("MOONSHINE_K3_PROFILE");
        engine->k3_profile = (prof && prof[0] == '1');
    }
    const char *peer0 = getenv("MOONSHINE_EP_PEER0");
    if (!peer0 || peer0[0] == '\0' || strcmp(peer0, "off") == 0) {
        return true;
    }
    const char *peer1 = getenv("MOONSHINE_EP_PEER1");
    if (peer1 && (peer1[0] == '\0' || strcmp(peer1, "off") == 0)) {
        peer1 = NULL;
    }

    char h0[128] = {0}, h1[128] = {0};
    uint16_t p0 = 0u, p1 = 0u;
    if (!k3_tp_parse_endpoint(peer0, K3_TP_DEFAULT_PORT0, h0, sizeof(h0), &p0)) {
        engine_error(error, error_size, "invalid MOONSHINE_EP_PEER0 '%s'", peer0);
        return false;
    }
    if (peer1 && !k3_tp_parse_endpoint(peer1, K3_TP_DEFAULT_PORT1, h1, sizeof(h1), &p1)) {
        engine_error(error, error_size, "invalid MOONSHINE_EP_PEER1 '%s'", peer1);
        return false;
    }
    if (!k3_tp_connect(&engine->ep_conn, h0, p0, peer1 ? h1 : NULL, peer1 ? p1 : 0u,
                       15000u, error, error_size)) {
        return false;
    }

    k3_tp_handshake local_hs;
    ep_build_handshake(engine, &local_hs);

    k3_tp_handshake peer_hs;
    if (!k3_tp_do_handshake(&engine->ep_conn, &local_hs, &peer_hs, error, error_size)) {
        k3_tp_conn_close(&engine->ep_conn);
        return false;
    }

    snprintf(engine->ep_peer0_host, sizeof(engine->ep_peer0_host), "%s", h0);
    engine->ep_peer0_port = p0;
    engine->ep_has_peer1 = (peer1 != NULL);
    if (peer1) {
        snprintf(engine->ep_peer1_host, sizeof(engine->ep_peer1_host), "%s", h1);
        engine->ep_peer1_port = p1;
    } else {
        engine->ep_peer1_host[0] = '\0';
        engine->ep_peer1_port = 0u;
    }
    engine->ep_link_desynced = false;
    engine->ep_max_prefill_tokens =
        peer_hs.max_prefill_tokens < local_hs.max_prefill_tokens ?
            peer_hs.max_prefill_tokens : local_hs.max_prefill_tokens;
    engine->ep_max_prefill_rows =
        peer_hs.max_prefill_rows < local_hs.max_prefill_rows ?
            peer_hs.max_prefill_rows : local_hs.max_prefill_rows;

    double ep_dlfu_hl = 16.0;
    {
        const char *hl_env = getenv("MOONSHINE_EP_DLFU_HL");
        if (hl_env && hl_env[0]) {
            const double v = strtod(hl_env, NULL);
            if (isfinite(v) && v > 0.0) ep_dlfu_hl = v;
        }
    }
    engine->ep_default_dlfu_hl = ep_dlfu_hl;

    if (!ergo_expert_cache_create_tiered(
            &engine->ep_tiered_cache,
            K3_ENGINE_MOE_LAYERS,
            K3_ENGINE_EXPERTS,
            local_slots_per_layer,
            peer_hs.r1_total_slots,
            ERGO_CACHE_POLICY_GLOBAL_DLFU,
            ep_dlfu_hl,
            true,
            error, error_size)) {
        k3_tp_conn_close(&engine->ep_conn);
        return false;
    }

    const size_t max_tokens = 8192u;
    const size_t max_rows = (size_t)1024u * K3_ENGINE_TOP_K; /* 16,384 rows per wave */
    const size_t latent_bytes = max_tokens * K3_ENGINE_LATENT * sizeof(uint16_t);
    const size_t out_bytes = max_rows * K3_ENGINE_LATENT * sizeof(uint16_t);
    if (hipHostMalloc(&engine->ep_latent_host, latent_bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostMalloc(&engine->ep_out_host, out_bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&engine->ep_out_dev, engine->ep_out_host, 0) != hipSuccess ||
        hipHostMalloc(&engine->ep_out_ids_host, max_rows * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&engine->ep_out_ids_dev, engine->ep_out_ids_host, 0) != hipSuccess ||
        hipHostMalloc(&engine->ep_demote_host, K3_ENGINE_EXPERT_BYTES, hipHostMallocMapped) != hipSuccess) {
        engine_error(error, error_size, "EP=2 host/device staging allocation failed");
        ep_destroy(engine);
        return false;
    }
    engine->ep_row_ids_host = (uint32_t *)malloc(max_rows * sizeof(uint32_t));
    if (!engine->ep_row_ids_host) {
        engine_error(error, error_size, "EP=2 row-index allocation failed");
        ep_destroy(engine);
        return false;
    }

    engine->ep_local_slots = ergo_expert_cache_local_slot_count(engine->ep_tiered_cache);
    engine->ep_remote_slots = peer_hs.r1_total_slots;
    engine->ep_r1_has_mzg2 = (peer_hs.r1_has_mzg2 != 0u);
    engine->ep_r1_has_prefetch =
        (peer_hs.capabilities & K3_TP_CAP_R1_PREFETCH) != 0u;
    engine->ep_r1_has_stats =
        (peer_hs.capabilities & K3_TP_CAP_STATS) != 0u;
    engine->ep_enabled = true;
    fprintf(stderr,
            "[k3-ep2] connected to %s:%u (v%u, L1=%u slots, L2=%u slots, "
            "r1_mzg2=%u, r1_pf=%u, r1_stats=%u, link1=%u, dlfu_hl=%.1f, max_tok=%u, max_rows=%u)\n",
            h0, (unsigned)p0, K3_TP_VERSION,
            engine->ep_local_slots, engine->ep_remote_slots,
            (unsigned)engine->ep_r1_has_mzg2, (unsigned)engine->ep_r1_has_prefetch,
            (unsigned)engine->ep_r1_has_stats,
            (unsigned)(engine->ep_conn.fd1 >= 0), engine->ep_default_dlfu_hl,
            engine->ep_max_prefill_tokens, engine->ep_max_prefill_rows);
    return true;
}

static bool ep_decode_moe_layer(
        k3_engine *engine,
        uint32_t layer,
        const k3_static_weight *routed_down,
        const k3_static_weight *shared_gate,
        const k3_static_weight *shared_up,
        const k3_static_weight *shared_down,
        const uint16_t expert_ids[K3_ENGINE_TOP_K],
        const k3_engine_expert_layout layouts[K3_ENGINE_TOP_K],
        uint32_t *out_hit_mask,
        uint64_t *out_physical_read_bytes,
        char *error,
        size_t error_size)
{
    if (engine->ep_link_desynced) {
        engine_error(error, error_size,
                     "layer-%u EP=2 peer link desynced after prior failure; reset or recreate engine",
                     layer);
        return false;
    }
    ep_drain_fill_acks(engine);

    k3_rlens_state *rl = engine->rlens;
    const uint16_t cache_layer = (uint16_t)(layer - 1u);
    const size_t latent_bytes = (size_t)K3_ENGINE_LATENT * sizeof(uint16_t);
    (void)routed_down;

    uint8_t protect_mask[K3_ENGINE_EXPERTS];
    memset(protect_mask, 0, sizeof(protect_mask));
    for (uint32_t r = 0u; r < K3_ENGINE_TOP_K; ++r) {
        protect_mask[expert_ids[r]] = 1u;
    }

    /* Match any pending Residual R-Lens prefetches in Rank-0 pf_ring against true
     * uncached misses (absent from BOTH Gorgon L1 and Sparky L2) BEFORE splitting
     * the remaining unmatched misses across Rank 0 and Rank 1. */
    int32_t pf_slot_rank[2u * K3_RLENS_MAX_QD];
    uint8_t pf_slot_issuer[2u * K3_RLENS_MAX_QD];
    for (uint32_t s = 0u; s < 2u * K3_RLENS_MAX_QD; s++) {
        pf_slot_rank[s] = -1;
        pf_slot_issuer[s] = 0u;
    }
    bool pf_covered[K3_ENGINE_TOP_K];
    bool r1_pf_covered[K3_ENGINE_TOP_K];
    memset(pf_covered, 0, sizeof(pf_covered));
    memset(r1_pf_covered, 0, sizeof(r1_pf_covered));
    uint32_t pf_matched_remaining = 0u;
    if (rl && ((rl->pending_layer == layer && rl->pending_count > 0u) ||
               (rl->pending_r1_layer == layer && rl->pending_r1_count > 0u))) {
        rl->stats.pf_lead_s += (rlens_now_s() - rl->pending_submit_s);
        rl->stats.pf_lead_count++;
    }
    if (rl && rl->pending_layer == layer && rl->pending_count > 0u) {
        for (uint32_t j = 0u; j < rl->pending_count; j++) {
            const uint16_t slot = rl->pending_slots[j];
            const uint16_t eid = rl->pending_experts[j];
            bool found = false;
            for (uint32_t r = 0u; r < K3_ENGINE_TOP_K; r++) {
                if (!pf_covered[r] && expert_ids[r] == eid &&
                    ergo_expert_cache_lookup(engine->ep_tiered_cache, cache_layer, eid) ==
                        ERGO_EXPERT_CACHE_NO_SLOT) {
                    pf_covered[r] = true;
                    pf_slot_rank[slot] = (int32_t)r;
                    pf_slot_issuer[slot] = rl->pending_issuer_rank[j];
                    pf_matched_remaining++;
                    rl->stats.pf_matched++;
                    rl->stats.r0_pf_matched++;
                    if (rl->pending_issuer_rank[j] < 3u) {
                        rl->stats.pf_rank_matched[rl->pending_issuer_rank[j]]++;
                    }
                    if (rl->pending_is_dsa) rl->stats.pf_dsa_matched++;
                    else rl->stats.pf_kda_matched++;
                    found = true;
                    break;
                }
            }
            if (!found) {
                rl->stats.pf_false_bytes += rl->pending_bytes[j];
                rl->stats.r0_pf_false_bytes += rl->pending_bytes[j];
            }
        }
        rl->pending_layer = 0u;
        rl->pending_count = 0u;
    }
    if (rl && rl->pending_r1_layer == layer && rl->pending_r1_count > 0u) {
        for (uint32_t j = 0u; j < rl->pending_r1_count; j++) {
            const uint16_t eid = rl->pending_r1_experts[j];
            bool found = false;
            for (uint32_t r = 0u; r < K3_ENGINE_TOP_K; r++) {
                if (!pf_covered[r] && !r1_pf_covered[r] && expert_ids[r] == eid &&
                    layouts[r].codec == K3_ENGINE_EXPERT_MZG2 &&
                    ergo_expert_cache_lookup(engine->ep_tiered_cache, cache_layer, eid) ==
                        ERGO_EXPERT_CACHE_NO_SLOT) {
                    r1_pf_covered[r] = true;
                    rl->stats.pf_matched++;
                    rl->stats.r1_pf_matched++;
                    if (rl->pending_r1_issuer_rank[j] < 3u) {
                        rl->stats.pf_rank_matched[rl->pending_r1_issuer_rank[j]]++;
                    }
                    if (rl->pending_r1_is_dsa) rl->stats.pf_dsa_matched++;
                    else rl->stats.pf_kda_matched++;
                    found = true;
                    break;
                }
            }
            if (!found) {
                rl->stats.pf_false_bytes += rl->pending_r1_bytes[j];
                rl->stats.r1_pf_false_bytes += rl->pending_r1_bytes[j];
            }
        }
        rl->pending_r1_layer = 0u;
        rl->pending_r1_count = 0u;
    }

    /* Pre-partition UNMATCHED MZG2 misses between Rank 0 and Rank 1:
     *  - Pin matched Rank-1 prefetches to Rank 1 so Sparky hits its pf_ring
     *    with zero duplicate NVMe read.
     *  - Sort remaining unmatched misses by ascending disk offset and assign
     *    ceil(m/2) to Rank 0 and floor(m/2) to Rank 1. */
    bool offload_rank[K3_ENGINE_TOP_K];
    uint32_t mzg2_miss_ranks[K3_ENGINE_TOP_K];
    uint32_t mzg2_miss_count = 0u;
    for (uint32_t r = 0u; r < K3_ENGINE_TOP_K; ++r) {
        offload_rank[r] = r1_pf_covered[r];
        if (pf_covered[r] || r1_pf_covered[r]) continue;
        const uint32_t cur_slot = ergo_expert_cache_lookup(
            engine->ep_tiered_cache, cache_layer, expert_ids[r]);
        if (cur_slot == ERGO_EXPERT_CACHE_NO_SLOT &&
            engine->ep_r1_has_mzg2 &&
            layouts[r].codec == K3_ENGINE_EXPERT_MZG2) {
            mzg2_miss_ranks[mzg2_miss_count++] = r;
        }
    }
    if (mzg2_miss_count >= 2u) {
        /* Insertion-sort by ascending disk offset so each NVMe gets a tight contiguous range. */
        for (uint32_t i = 1u; i < mzg2_miss_count; ++i) {
            const uint32_t rk = mzg2_miss_ranks[i];
            const uint64_t off = layouts[rk].read_offset;
            uint32_t j = i;
            while (j > 0u && layouts[mzg2_miss_ranks[j - 1u]].read_offset > off) {
                mzg2_miss_ranks[j] = mzg2_miss_ranks[j - 1u];
                j--;
            }
            mzg2_miss_ranks[j] = rk;
        }
        const uint32_t r1_target = mzg2_miss_count >> 1u;
        const uint32_t r0_keep = mzg2_miss_count - r1_target;
        for (uint32_t i = r0_keep; i < mzg2_miss_count; ++i) {
            offload_rank[mzg2_miss_ranks[i]] = true;
        }
    }

    uint16_t plan_ids[K3_ENGINE_TOP_K];
    uint32_t plan_ranks[K3_ENGINE_TOP_K];
    uint32_t plan_count = 0u;
    for (uint32_t r = 0u; r < K3_ENGINE_TOP_K; ++r) {
        if (!offload_rank[r]) {
            plan_ids[plan_count] = expert_ids[r];
            plan_ranks[plan_count] = r;
            plan_count++;
        }
    }

    ergo_expert_cache_access plan_accesses[K3_ENGINE_TOP_K];
    ergo_expert_cache_access accesses[K3_ENGINE_TOP_K];
    memset(accesses, 0, sizeof(accesses));
    if (plan_count > 0u) {
        if (!ergo_expert_cache_plan(engine->ep_tiered_cache, cache_layer,
                                    plan_ids, (uint16_t)plan_count, plan_accesses,
                                    error, error_size)) {
            return false;
        }
        for (uint32_t i = 0u; i < plan_count; ++i) {
            accesses[plan_ranks[i]] = plan_accesses[i];
        }
    }

    /* Partition top-16 into Rank 0 L1 hits, Rank 0 NVMe misses, and Rank 1 tasks. */
    uint32_t r0_hit_ranks[K3_ENGINE_TOP_K];
    uint32_t r0_hit_count = 0u;
    uint32_t r0_miss_ranks[K3_ENGINE_TOP_K];
    uint32_t r0_miss_count = 0u;

    k3_tp_moe_task r1_tasks[K3_ENGINE_TOP_K];
    uint32_t r1_task_ranks[K3_ENGINE_TOP_K];
    uint32_t r1_admit_slots[K3_ENGINE_TOP_K];
    uint32_t r1_task_count = 0u;
    uint32_t hit_mask = 0u;
    uint64_t physical_read_bytes = 0u;
    uint64_t r1_physical_read_bytes = 0u;

    for (uint32_t r = 0u; r < K3_ENGINE_TOP_K; ++r) {
        if (offload_rank[r]) {
            physical_read_bytes += layouts[r].read_bytes;
            r1_physical_read_bytes += layouts[r].read_bytes;
            uint32_t r_slot = ERGO_EXPERT_CACHE_NO_SLOT;
            uint32_t flags = K3_TP_MOE_TASK_LOCAL_NVME;
            if (ergo_expert_cache_reserve_remote_decode_admit(
                    engine->ep_tiered_cache, cache_layer, expert_ids[r],
                    protect_mask, &r_slot)) {
                flags |= K3_TP_MOE_TASK_ADMIT_L2;
            }
            r1_tasks[r1_task_count].r1_slot =
                (r_slot != ERGO_EXPERT_CACHE_NO_SLOT) ? (r_slot - engine->ep_local_slots) : 0u;
            r1_tasks[r1_task_count].row_count = 1u;
            r1_tasks[r1_task_count].expert_id = expert_ids[r];
            r1_tasks[r1_task_count].flags = flags;
            r1_task_ranks[r1_task_count] = r;
            r1_admit_slots[r1_task_count] = r_slot;
            r1_task_count++;
        } else if (accesses[r].hit) {
            hit_mask |= (1u << r);
            if (accesses[r].source_slot < engine->ep_local_slots) {
                r0_hit_ranks[r0_hit_count++] = r;
            } else {
                r1_tasks[r1_task_count].r1_slot =
                    accesses[r].source_slot - engine->ep_local_slots;
                r1_tasks[r1_task_count].row_count = 1u;
                r1_tasks[r1_task_count].expert_id = expert_ids[r];
                r1_tasks[r1_task_count].flags = K3_TP_MOE_TASK_CACHE_HIT;
                r1_task_ranks[r1_task_count] = r;
                r1_admit_slots[r1_task_count] = ERGO_EXPERT_CACHE_NO_SLOT;
                r1_task_count++;
            }
        } else {
            physical_read_bytes += layouts[r].read_bytes;
            if (!pf_covered[r]) {
                r0_miss_ranks[r0_miss_count++] = r;
            }
        }
    }

    if (rl) {
        const uint32_t total_hits = (uint32_t)__builtin_popcount(hit_mask);
        rl->stats.layers_decoded++;
        rl->stats.demand_accesses += K3_ENGINE_TOP_K;
        rl->stats.demand_hits += total_hits;
        rl->stats.demand_misses += (K3_ENGINE_TOP_K - total_hits);
        rl->stats.demand_read_bytes += physical_read_bytes;
        rl->stats.r1_demand_read_bytes += r1_physical_read_bytes;
        if (rl->cfg.parity_hash) {
            rl->stats.route_ids_fnv64 = rlens_fnv64_update(
                rl->stats.route_ids_fnv64, expert_ids, K3_ENGINE_TOP_K * sizeof(uint16_t));
            rl->stats.route_fnv64 = rlens_fnv64_update(
                rl->stats.route_fnv64, expert_ids, K3_ENGINE_TOP_K * sizeof(uint16_t));
            rl->stats.route_fnv64 = rlens_fnv64_update(
                rl->stats.route_fnv64, &hit_mask, sizeof(hit_mask));
            rl->stats.weight_fnv64 = rlens_fnv64_update(
                rl->stats.weight_fnv64, engine->route_weights_host,
                K3_ENGINE_TOP_K * sizeof(float));
        }
    }

    bool r1_rpc_inflight = false;
    auto abort_ep = [&]() {
        if (r1_rpc_inflight) {
            ep_mark_link_desynced(engine);
            r1_rpc_inflight = false;
        }
        k3_striped_io_drain_ignore(engine->staging_ring);
        if (rl) rlens_drain_all(engine);
        (void)hipStreamSynchronize(engine->expert_stream);
        (void)hipStreamSynchronize(engine->shared_stream);
        for (uint32_t i = 0u; i < r1_task_count; ++i) {
            if (r1_admit_slots[i] != ERGO_EXPERT_CACHE_NO_SLOT) {
                ergo_expert_cache_cancel_remote_fill(engine->ep_tiered_cache, r1_admit_slots[i]);
            }
        }
        ergo_expert_cache_abort(engine->ep_tiered_cache);
    };

    /* 1. Dispatch Rank-1 RPC immediately so Sparky runs in parallel with Gorgon! */
    if (r1_task_count > 0u) {
        k3_tp_msg_hdr hdr;
        hdr.cmd = K3_TP_CMD_MOE_DECODE;
        hdr.flags = 0u;
        hdr.arg0 = layer;
        hdr.arg1 = r1_task_count;
        hdr.arg2 = 1u;
        r1_rpc_inflight = true;
        if (!k3_tp_send_two(engine->ep_conn.fd0, &hdr, sizeof(hdr),
                            r1_tasks, r1_task_count * sizeof(k3_tp_moe_task),
                            error, error_size) ||
            !k3_tp_send_all(engine->ep_conn.fd0, engine->ep_latent_host,
                            latent_bytes, error, error_size)) {
            abort_ep();
            return false;
        }
#ifdef MOONSHINE_ENABLE_FAULT_INJECT
        {
            const char *fi = getenv("MOONSHINE_EP_TEST_FAULT");
            if (fi && strcmp(fi, "mid_decode_desync") == 0) {
                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                engine_error(error, error_size,
                             "injected fault mid-decode with R1 RPC inflight layer=%u", layer);
                abort_ep();
                return false;
            }
        }
#endif
    }

    /* 2. Submit Rank-0 local NVMe misses immediately. */
    uint32_t next_miss = 0u;
    k3_striped_io_req requests[K3_ENGINE_STREAM_QD];
    uint16_t initial_count = 0u;
    while (next_miss < r0_miss_count && initial_count < K3_ENGINE_STREAM_QD) {
        const uint32_t rank = r0_miss_ranks[next_miss++];
        requests[initial_count++] = make_expert_request(engine, rank, &layouts[rank]);
    }
    if (initial_count &&
        !k3_striped_io_submit_batch(engine->staging_ring, requests, initial_count,
                                    error, error_size)) {
        abort_ep();
        return false;
    }

    /* 3. Launch shared expert + Rank-0 L1 hits while NVMe and Rank 1 execute. */
    if (!k3_static_weight_gemv_bf16(
            shared_gate, engine->moe_scratch[M_SHARED_GATE],
            engine->scratch[S_POST_NORM], engine->shared_stream) ||
        !k3_static_weight_gemv_bf16(
            shared_up, engine->moe_scratch[M_SHARED_UP],
            engine->scratch[S_POST_NORM], engine->shared_stream) ||
        !k3_rocm_situ_bf16(
            engine->moe_scratch[M_SHARED_ACTIVATION],
            engine->moe_scratch[M_SHARED_GATE],
            engine->moe_scratch[M_SHARED_UP],
            K3_ENGINE_SHARED_HIDDEN, 4.0f, 25.0f, engine->shared_stream) ||
        !k3_static_weight_gemv_bf16(
            shared_down, engine->moe_scratch[M_SHARED_OUTPUT],
            engine->moe_scratch[M_SHARED_ACTIVATION], engine->shared_stream)) {
        engine_error(error, error_size, "layer-%u EP=2 shared MoE launch failed", layer);
        abort_ep();
        return false;
    }
    bool rl_d1_gemv_launched = false;
    bool rl_d1_prepared = false;
    bool rl_d1_submitted = false;
    if (rl && (rl->cfg.mode == K3_RLENS_R0_D1 || rl->cfg.mode == K3_RLENS_B1B_D1) &&
        layer + 1u < K3_ENGINE_LAYERS &&
        !(rl->cfg.skip_attnres_boundary && ((layer + 1u) % 12u == 0u))) {
        if (!k3_rocm_bf16_gemv_f32(
                rl->logits_dev, rl->router_weight_dev[layer],
                engine->scratch[S_POST_NORM],
                K3_ENGINE_EXPERTS, K3_ENGINE_HIDDEN, engine->shared_stream) ||
            hipEventRecord(rl->ev_d1, engine->shared_stream) != hipSuccess) {
            engine_error(error, error_size, "layer-%u EP=2 R-Lens d1 gemv launch failed", layer);
            abort_ep();
            return false;
        }
        rl_d1_gemv_launched = true;
    }
    for (uint32_t h = 0u; h < r0_hit_count; ++h) {
        const uint32_t rank = r0_hit_ranks[h];
        uint8_t *base = (uint8_t *)k3_engine_cache_slot(engine, accesses[rank].source_slot);
        if (!base || !launch_expert(engine, rank, base, &layouts[rank])) {
            engine_error(error, error_size, "layer-%u EP=2 L1 hit launch failed", layer);
            abort_ep();
            return false;
        }
    }

    bool r0_mzg2_decoded[K3_ENGINE_TOP_K];
    memset(r0_mzg2_decoded, 0, sizeof(r0_mzg2_decoded));

    /* Consume matched R-Lens prefetches in Rank-0 pf_ring immediately after L1 hits. */
    if (pf_matched_remaining > 0u) {
        const double t_match_start = rlens_now_s();
        const uint32_t pf_total_slots = 2u * rl->alloc_qd;
        bool did_initial_peek = false;
        while (pf_matched_remaining > 0u) {
            k3_striped_io_done pf_comps[2u * K3_RLENS_MAX_QD];
            uint16_t pf_got = 0u;
            bool from_peek = false;
            const double tw0 = rlens_now_s();
            if (!did_initial_peek) {
                did_initial_peek = true;
                if (!k3_striped_io_peek(rl->ring, pf_comps, (uint16_t)pf_total_slots,
                                        &pf_got, error, error_size)) {
                    abort_ep();
                    return false;
                }
                if (pf_got > 0u) {
                    from_peek = true;
                }
            }
            if (!from_peek) {
                if (!k3_striped_io_wait(rl->ring, pf_comps, (uint16_t)pf_total_slots,
                                        &pf_got, error, error_size)) {
                    abort_ep();
                    return false;
                }
            }
            const double tw1 = rlens_now_s();
            if (!from_peek) {
                rl->stats.pf_wait_s += (tw1 - tw0);
            }
            for (uint16_t i = 0u; i < pf_got; i++) {
                const uint16_t slot = pf_comps[i].slot;
                const uint32_t comp_layer = (uint32_t)(pf_comps[i].user_data >> 8);
                if (slot < pf_total_slots) rl->slot_inflight[slot] = false;
                if (comp_layer != layer || slot >= pf_total_slots || pf_slot_rank[slot] < 0) {
                    continue;
                }
                const uint32_t rank = (uint32_t)pf_slot_rank[slot];
                pf_slot_rank[slot] = -1;
                const uint64_t required_bytes = expert_required_read_bytes(&layouts[rank]);
                if (pf_comps[i].result < 0 || (uint64_t)pf_comps[i].result < required_bytes) {
                    engine_error(error, error_size,
                                 "layer-%u EP=2 R-Lens completion slot=%u rank=%u result=%d",
                                 layer, slot, rank, pf_comps[i].result);
                    abort_ep();
                    return false;
                }
                const uint8_t ir = pf_slot_issuer[slot];
                if (from_peek) {
                    rl->stats.pf_ready_at_route++;
                    rl->stats.r0_pf_ready_at_first_check++;
                } else {
                    rl->stats.r0_pf_wait_count++;
                }
                if (from_peek || (tw1 - t_match_start) < 0.00015) {
                    rl->stats.pf_done_before_demand++;
                    if (ir < 3u) rl->stats.pf_rank_done[ir]++;
                } else {
                    rl->stats.pf_joined++;
                    if (ir < 3u) rl->stats.pf_rank_joined[ir]++;
                }
                void *cache_destination = accesses[rank].admit ?
                    k3_engine_cache_slot(engine, accesses[rank].destination_slot) : NULL;
                uint8_t *base = NULL;
                if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG2) {
                    engine->mzg2_errors_host[rank] = 0u;
                    void *decode_target = accesses[rank].admit ?
                        cache_destination : engine->mzg2_prefill_output[rank % K3_ENGINE_STREAM_QD];
                    if (!decode_target ||
                        !k3_mzg2_store_launch(
                            engine->mzg2_store, layer, expert_ids[rank],
                            rl->host[slot], rl->dev[slot],
                            layouts[rank].read_bytes, decode_target,
                            &engine->mzg2_errors_device[rank],
                            engine->expert_stream, error, error_size)) {
                        abort_ep();
                        return false;
                    }
                    r0_mzg2_decoded[rank] = true;
                    base = (uint8_t *)decode_target;
                } else {
                    base = (uint8_t *)rl->dev[slot] +
                           (layouts[rank].physical_start - layouts[rank].aligned_start);
                }
                if (!launch_expert(engine, rank, base, &layouts[rank])) {
                    abort_ep();
                    return false;
                }
                if (accesses[rank].admit && layouts[rank].codec != K3_ENGINE_EXPERT_MZG2 &&
                    cache_destination) {
                    if (hipMemcpyAsync(cache_destination, base, K3_ENGINE_EXPERT_BYTES,
                                       hipMemcpyDeviceToDevice, engine->expert_stream) != hipSuccess) {
                        abort_ep();
                        return false;
                    }
                }
                pf_matched_remaining--;
            }
        }
    }

    if (engine->k3_profile) {
        engine->prof_r0_hits += r0_hit_count;
        engine->prof_r0_misses += r0_miss_count;
        for (uint32_t i = 0u; i < r1_task_count; ++i) {
            if (r1_tasks[i].flags & K3_TP_MOE_TASK_LOCAL_NVME) engine->prof_r1_misses++;
            else engine->prof_r1_hits++;
        }
    }

    /* 4. Wait and launch Rank-0 NVMe misses (with zero-bubble R-Lens L+1 backfill). */
    uint32_t completed_misses = 0u;
    while (completed_misses < r0_miss_count) {
        if (rl_d1_gemv_launched && !rl_d1_submitted &&
            next_miss == r0_miss_count &&
            k3_striped_io_inflight(engine->staging_ring) <= rl->cfg.fire_at_inflight) {
            if (!rl_d1_prepared) {
                if (hipEventSynchronize(rl->ev_d1) != hipSuccess ||
                    !rlens_prepare_target(engine, layer + 1u, true, 0u, 0.0f, false, error, error_size)) {
                    abort_ep();
                    return false;
                }
                rl_d1_prepared = true;
            }
            if (!rlens_submit_prepared(engine, error, error_size)) {
                abort_ep();
                return false;
            }
            rl_d1_submitted = true;
        }
        k3_striped_io_done completions[K3_ENGINE_STREAM_QD];
        uint16_t completion_count = 0u;
        const double t_io0 = (engine->k3_profile || rl) ? ep_now_s() : 0.0;
        if (!k3_striped_io_wait(engine->staging_ring, completions,
                                K3_ENGINE_STREAM_QD, &completion_count,
                                error, error_size)) {
            abort_ep();
            return false;
        }
        if (engine->k3_profile || rl) {
            const double dt_io = ep_now_s() - t_io0;
            if (engine->k3_profile) engine->prof_r0_io_s += dt_io;
            if (rl) rl->stats.io_wait_demand_s += dt_io;
        }
        uint16_t refill_count = 0u;
        while (next_miss < r0_miss_count && refill_count < completion_count) {
            const uint32_t rank = r0_miss_ranks[next_miss++];
            requests[refill_count++] = make_expert_request(engine, rank, &layouts[rank]);
        }
        if (refill_count &&
            !k3_striped_io_submit_batch(engine->staging_ring, requests, refill_count,
                                        error, error_size)) {
            abort_ep();
            return false;
        }
        if (rl_d1_gemv_launched && !rl_d1_prepared &&
            hipEventQuery(rl->ev_d1) == hipSuccess) {
            if (!rlens_prepare_target(engine, layer + 1u, true, 0u, 0.0f, false, error, error_size)) {
                abort_ep();
                return false;
            }
            rl_d1_prepared = true;
        }
        for (uint16_t i = 0u; i < completion_count; ++i) {
            const uint32_t rank = (uint32_t)completions[i].user_data;
            const uint64_t required_bytes =
                rank < K3_ENGINE_TOP_K ? expert_required_read_bytes(&layouts[rank]) : UINT64_MAX;
            if (rank >= K3_ENGINE_TOP_K || completions[i].slot != rank ||
                completions[i].result < 0 || (uint64_t)completions[i].result < required_bytes) {
                engine_error(error, error_size, "layer-%u EP=2 R0 read failed rank=%u", layer, rank);
                abort_ep();
                return false;
            }
            void *cache_destination = accesses[rank].admit ?
                k3_engine_cache_slot(engine, accesses[rank].destination_slot) : NULL;

            /* Async demotion over link1 only when Rank 1 has no local NVMe; when
             * Rank 1 has local MZG2, it populates L2 directly via ADMIT_L2 with
             * zero USB4 fill traffic or host-sync stalls. */
            if (!engine->ep_r1_has_mzg2 &&
                accesses[rank].admit && accesses[rank].evicted &&
                cache_destination && engine->ep_conn.fd1 >= 0 &&
                engine->ep_pending_fills < 32u) {
                uint32_t r_slot = ERGO_EXPERT_CACHE_NO_SLOT;
                if (ergo_expert_cache_reserve_remote_demotion(
                        engine->ep_tiered_cache,
                        accesses[rank].victim_layer,
                        accesses[rank].victim_expert,
                        cache_layer, protect_mask, &r_slot)) {
                    if (hipStreamSynchronize(engine->expert_stream) == hipSuccess &&
                        hipMemcpy(engine->ep_demote_host, cache_destination,
                                  K3_ENGINE_EXPERT_BYTES, hipMemcpyDeviceToHost) == hipSuccess) {
                        uint64_t seq = ++engine->ep_fill_seq;
                        k3_tp_fill_hdr fh;
                        fh.cmd = K3_TP_FILL_RAW;
                        fh.r1_slot = r_slot - engine->ep_local_slots;
                        fh.layer = (uint32_t)accesses[rank].victim_layer + 1u;
                        fh.expert_id = accesses[rank].victim_expert;
                        fh.seq = seq;
                        fh.payload_bytes = K3_ENGINE_EXPERT_BYTES;
                        char ferr[128];
                        if (k3_tp_send_two(engine->ep_conn.fd1, &fh, sizeof(fh),
                                           engine->ep_demote_host, K3_ENGINE_EXPERT_BYTES,
                                           ferr, sizeof(ferr))) {
                            for (uint32_t s = 0u; s < 64u; ++s) {
                                if (!engine->ep_fill_slots[s].active) {
                                    engine->ep_fill_slots[s].active = true;
                                    engine->ep_fill_slots[s].seq = seq;
                                    engine->ep_fill_slots[s].remote_slot = r_slot;
                                    engine->ep_fill_slots[s].layer = accesses[rank].victim_layer;
                                    engine->ep_fill_slots[s].expert_id = accesses[rank].victim_expert;
                                    engine->ep_pending_fills++;
                                    break;
                                }
                            }
                        } else {
                            ergo_expert_cache_cancel_remote_fill(engine->ep_tiered_cache, r_slot);
                        }
                    } else {
                        ergo_expert_cache_cancel_remote_fill(engine->ep_tiered_cache, r_slot);
                    }
                }
            }

            uint8_t *base = NULL;
            if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG2) {
                engine->mzg2_errors_host[rank] = 0u;
                void *decode_target = accesses[rank].admit ?
                    cache_destination : engine->mzg2_prefill_output[rank % K3_ENGINE_STREAM_QD];
                if (!decode_target ||
                    !k3_mzg2_store_launch(
                        engine->mzg2_store, layer, expert_ids[rank],
                        engine->staging_host[rank], engine->staging_device[rank],
                        layouts[rank].read_bytes, decode_target,
                        &engine->mzg2_errors_device[rank],
                        engine->expert_stream, error, error_size)) {
                    abort_ep();
                    return false;
                }
                r0_mzg2_decoded[rank] = true;
                base = (uint8_t *)decode_target;
            } else {
                base = (uint8_t *)engine->staging_device[rank] +
                       (layouts[rank].physical_start - layouts[rank].aligned_start);
            }
            if (!launch_expert(engine, rank, base, &layouts[rank])) {
                abort_ep();
                return false;
            }
            if (accesses[rank].admit && layouts[rank].codec != K3_ENGINE_EXPERT_MZG2 &&
                cache_destination) {
                if (hipMemcpyAsync(cache_destination, base, K3_ENGINE_EXPERT_BYTES,
                                   hipMemcpyDeviceToDevice, engine->expert_stream) != hipSuccess) {
                    abort_ep();
                    return false;
                }
            }
            completed_misses++;
        }
    }

    /* Fire layer L+1 R-Lens prefetches BEFORE waiting on Sparky RPC or expert_stream
     * sync so Gorgon's NVMe overlaps both R1 tail and layer L+1 attention! */
    if (rl_d1_gemv_launched && !rl_d1_submitted) {
        if (!rl_d1_prepared) {
            if (hipEventSynchronize(rl->ev_d1) != hipSuccess ||
                !rlens_prepare_target(engine, layer + 1u, true, 0u, 0.0f, false, error, error_size)) {
                abort_ep();
                return false;
            }
            rl_d1_prepared = true;
        }
        if (!rlens_submit_prepared(engine, error, error_size)) {
            abort_ep();
            return false;
        }
        rl_d1_submitted = true;
    }

    /* 5. Receive Rank-1 outputs and copy into exact canonical M_EXPERT_OUTPUTS[rank]. */
    if (r1_task_count > 0u) {
        const double t_w0 = (engine->k3_profile || rl) ? ep_now_s() : 0.0;
        if (!k3_tp_recv_all(engine->ep_conn.fd0, engine->ep_out_host,
                            (size_t)r1_task_count * latent_bytes, error, error_size)) {
            abort_ep();
            return false;
        }
        r1_rpc_inflight = false;
        if (engine->k3_profile || rl) {
            const double dt_w = ep_now_s() - t_w0;
            if (engine->k3_profile) engine->prof_r1_wire_s += dt_w;
            if (rl) rl->stats.ep_peer_wait_s += dt_w;
        }
        for (uint32_t i = 0u; i < r1_task_count; ++i) {
            const uint32_t rank = r1_task_ranks[i];
            uint8_t *dst = (uint8_t *)engine->moe_scratch[M_EXPERT_OUTPUTS] +
                           (uint64_t)rank * latent_bytes;
            if (hipMemcpyAsync(dst,
                               (const uint8_t *)engine->ep_out_host + (size_t)i * latent_bytes,
                               latent_bytes, hipMemcpyHostToDevice,
                               engine->expert_stream) != hipSuccess) {
                abort_ep();
                return false;
            }
        }
    }

    const double t_es0 = engine->k3_profile ? ep_now_s() : 0.0;
    if (hipStreamSynchronize(engine->expert_stream) != hipSuccess) {
        engine_error(error, error_size, "layer-%u EP=2 expert stream sync failed", layer);
        abort_ep();
        return false;
    }
    if (engine->k3_profile) engine->prof_exp_sync_s += ep_now_s() - t_es0;
    if (engine->mzg2_store) {
        for (uint32_t rank = 0u; rank < K3_ENGINE_TOP_K; ++rank) {
            if (r0_mzg2_decoded[rank] &&
                engine->mzg2_errors_host[rank] != 0u) {
                engine_error(error, error_size, "layer-%u EP=2 MZG2 error 0x%x",
                             layer, engine->mzg2_errors_host[rank]);
                abort_ep();
                return false;
            }
        }
    }

    if (plan_count > 0u &&
        !ergo_expert_cache_commit(engine->ep_tiered_cache, error, error_size)) {
        abort_ep();
        return false;
    }
    for (uint32_t i = 0u; i < r1_task_count; ++i) {
        if (r1_admit_slots[i] != ERGO_EXPERT_CACHE_NO_SLOT) {
            ergo_expert_cache_complete_remote_decode_admit(
                engine->ep_tiered_cache, r1_admit_slots[i],
                cache_layer, (uint16_t)r1_tasks[i].expert_id);
        }
    }

    if (out_hit_mask) *out_hit_mask = hit_mask;
    if (out_physical_read_bytes) *out_physical_read_bytes = physical_read_bytes;
    return true;
}

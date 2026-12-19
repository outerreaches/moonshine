/*
 * Opt-in strictly bit-exact Residual R-Lens Delta=1.0 shadow timing &
 * 1-slot 4 KiB-aligned compressed prefix prefetcher for Amazon Ergo 1.1T.
 *
 * Guarantees 0.000000 bit-identical outputs:
 *   - Dedicated double-buffered 2-bank x 1-slot k3_io_uring (`pf_ring`, 72 MiB).
 *   - Bank `target_layer & 1` is GPU-free after finalize_pending_decode_layer()
 *     at layer L (which follows main_stream's wait on L-1's expert_done_event).
 *   - On a match, joins in-flight prefix, fetches complementary suffix ONCE via
 *     k3_io_uring_submit_at() into contiguous pf_host[bank], and feeds the exact
 *     unmodified ergo_mzg2_store_launch() + GPU checksum + MXFP4 GEMV.
 *   - False prefetches never mutate ergo_expert_cache residency.
 */

struct ergo_rlens_state {
    ergo_rlens_config cfg;

    k3_io_uring *pf_ring;
    void        *pf_host[2];
    void        *pf_dev[2];
    bool         slot_inflight[2];
    int32_t      slot_result[2];
    uint64_t     slot_udata[2];

    float       *zraw_host;      /* [256] HIP-mapped */
    float       *zraw_dev;
    float       *vtmp_host;      /* [32] HIP-mapped */
    float       *vtmp_dev;
    hipEvent_t   ev_hint;

    float        router_bias_host[ERGO_LAYER_COUNT][ERGO_ROUTED_EXPERTS_PER_LAYER];

    /* Optional Logit-Res r=32 model loaded from ER32 file (for R32_D1 mode) */
    bool         r32_loaded;
    uint32_t     r32_rank;
    float        r32_c[ERGO_LAYER_COUNT];
    float        r32_beff[ERGO_LAYER_COUNT][ERGO_ROUTED_EXPERTS_PER_LAYER];
    float       *r32_A_host[ERGO_LAYER_COUNT]; /* [256 * rank] */
    uint16_t    *r32_V_dev[ERGO_LAYER_COUNT];  /* [rank * 8192] BF16 */

    /* Dump-calib scratch */
    FILE        *dump_fp;
    uint16_t    *dump_prev_h;    /* [8192] BF16 */
    float        dump_prev_zraw[ERGO_ROUTED_EXPERTS_PER_LAYER];
    float        dump_true_z[ERGO_ROUTED_EXPERTS_PER_LAYER];
    bool         dump_prev_valid;

    /* Pending in-flight prefetch or shadow timestamp for layer L+1 */
    uint32_t     pending_layer;
    bool         pending_active;
    bool         pending_prev_had_misses;
    uint16_t     pending_eid;
    uint16_t     pending_bank;
    uint32_t     pending_prefix_bytes;
    uint32_t     pending_full_bytes;
    double       pending_submit_s;
    double       pending_hint_wait_s;

    /* Shadow lead samples for percentiles */
    double      *shadow_miss_ms;
    uint32_t     shadow_miss_cap;
    uint32_t     shadow_miss_n;
    double      *shadow_0miss_ms;
    uint32_t     shadow_0miss_cap;
    uint32_t     shadow_0miss_n;

    ergo_rlens_stats stats;
};

static double ergo_rlens_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t ergo_fnv64_update(uint64_t h, const void *data, size_t nbytes) {
    if (h == 0u) h = UINT64_C(14695981039346656037);
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static void ergo_rlens_push_sample(double **arr, uint32_t *n, uint32_t *cap, double val) {
    if (*n >= *cap) {
        uint32_t ncap = (*cap == 0u) ? 4096u : (*cap * 2u);
        double *na = (double *)realloc(*arr, (size_t)ncap * sizeof(double));
        if (!na) return;
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*n)++] = val;
}

static int ergo_rlens_cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double ergo_rlens_pct(const double *sorted, uint32_t n, double q) {
    if (n == 0u) return 0.0;
    double idx = q * (double)(n - 1u);
    uint32_t lo = (uint32_t)floor(idx), hi = (uint32_t)ceil(idx);
    if (hi >= n) hi = n - 1u;
    return sorted[lo] * (1.0 - (idx - (double)lo)) + sorted[hi] * (idx - (double)lo);
}

static void ergo_rlens_drain_all(ergo_worker *w) {
    if (!w || !w->rlens) return;
    ergo_rlens_state *rl = w->rlens;
    if (rl->pf_ring) {
        while (k3_io_uring_outstanding(rl->pf_ring) > 0u) {
            k3_io_completion comps[4];
            uint16_t got = 0u;
            char dummy[64];
            if (!k3_io_uring_wait(rl->pf_ring, comps, 4u, &got, dummy, sizeof(dummy))) break;
        }
    }
    rl->slot_inflight[0] = false;
    rl->slot_inflight[1] = false;
    rl->pending_active = false;
    rl->pending_layer = 0u;
    rl->dump_prev_valid = false;
}

static inline void ergo_rlens_record_cqe(ergo_rlens_state *rl, const k3_io_completion *c) {
    if (c->buffer_index < 2u) {
        rl->slot_inflight[c->buffer_index] = false;
        rl->slot_result[c->buffer_index] = c->result;
        rl->slot_udata[c->buffer_index] = c->user_data;
    }
}

static bool ergo_rlens_drain_bank(ergo_rlens_state *rl, uint16_t bank, char *error, size_t error_size) {
    if (!rl->pf_ring || !rl->slot_inflight[bank]) return true;
    const double t0 = ergo_rlens_now_s();
    while (rl->slot_inflight[bank]) {
        if (k3_io_uring_outstanding(rl->pf_ring) == 0u) {
            rl->slot_inflight[0] = false;
            rl->slot_inflight[1] = false;
            break;
        }
        k3_io_completion comps[4];
        uint16_t got = 0u;
        if (!k3_io_uring_wait(rl->pf_ring, comps, 4u, &got, error, error_size)) {
            return false;
        }
        for (uint16_t i = 0u; i < got; i++) {
            ergo_rlens_record_cqe(rl, &comps[i]);
        }
    }
    rl->stats.pf_unmatched_drain_s += (ergo_rlens_now_s() - t0);
    return true;
}

static void ergo_rlens_release_r32(ergo_rlens_state *rl) {
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        free(rl->r32_A_host[l]);
        rl->r32_A_host[l] = nullptr;
        if (rl->r32_V_dev[l]) {
            (void)hipFree(rl->r32_V_dev[l]);
            rl->r32_V_dev[l] = nullptr;
        }
    }
    rl->r32_loaded = false;
    rl->r32_rank = 0u;
}

static void ergo_rlens_destroy(ergo_worker *w) {
    if (!w || !w->rlens) return;
    ergo_rlens_state *rl = w->rlens;
    ergo_rlens_drain_all(w);
    if (rl->pf_ring) k3_io_uring_destroy(rl->pf_ring);
    for (int b = 0; b < 2; b++) {
        if (rl->pf_host[b]) (void)hipHostFree(rl->pf_host[b]);
    }
    if (rl->zraw_host) (void)hipHostFree(rl->zraw_host);
    if (rl->vtmp_host) (void)hipHostFree(rl->vtmp_host);
    if (rl->ev_hint) (void)hipEventDestroy(rl->ev_hint);
    if (rl->dump_fp) fclose(rl->dump_fp);
    free(rl->dump_prev_h);
    free(rl->shadow_miss_ms);
    free(rl->shadow_0miss_ms);
    ergo_rlens_release_r32(rl);
    free(rl);
    w->rlens = nullptr;
}

static bool ergo_rlens_ensure_base(ergo_worker *w, char *error, size_t error_size) {
    if (w->rlens) return true;
    ergo_rlens_state *rl = (ergo_rlens_state *)calloc(1u, sizeof(*rl));
    if (!rl) {
        set_error(error, error_size, "OOM allocating ergo_rlens_state");
        return false;
    }
    if (hipHostMalloc(&rl->zraw_host, ERGO_ROUTED_EXPERTS_PER_LAYER * sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&rl->zraw_dev, rl->zraw_host, 0) != hipSuccess ||
        hipHostMalloc(&rl->vtmp_host, 64u * sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&rl->vtmp_dev, rl->vtmp_host, 0) != hipSuccess ||
        hipEventCreateWithFlags(&rl->ev_hint, hipEventDisableTiming) != hipSuccess) {
        w->rlens = rl;
        ergo_rlens_destroy(w);
        set_error(error, error_size, "Failed allocating Ergo R-Lens HIP buffers");
        return false;
    }
    for (uint32_t l = 1u; l < w->active_layers; l++) {
        if (w->layers[l].router_bias) {
            if (hipMemcpy(rl->router_bias_host[l], w->layers[l].router_bias,
                          ERGO_ROUTED_EXPERTS_PER_LAYER * sizeof(float),
                          hipMemcpyDeviceToHost) != hipSuccess) {
                w->rlens = rl;
                ergo_rlens_destroy(w);
                set_error(error, error_size, "Failed copying Ergo router_bias[%u]", l);
                return false;
            }
        }
    }
    w->rlens = rl;
    return true;
}

static bool ergo_rlens_ensure_ring(ergo_worker *w, char *error, size_t error_size) {
    ergo_rlens_state *rl = w->rlens;
    if (rl->pf_ring) return true;
    struct iovec iovs[2];
    for (int b = 0; b < 2; b++) {
        if (hipHostMalloc(&rl->pf_host[b], kStagingSlotBytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&rl->pf_dev[b], rl->pf_host[b], 0) != hipSuccess ||
            ((uintptr_t)rl->pf_host[b] % kPageAlign) != 0u) {
            set_error(error, error_size, "Failed allocating Ergo R-Lens staging bank %d", b);
            return false;
        }
        iovs[b].iov_base = rl->pf_host[b];
        iovs[b].iov_len = kStagingSlotBytes;
    }
    if (!k3_io_uring_create(&rl->pf_ring, iovs, 2u, error, error_size)) {
        return false;
    }
    return true;
}

extern "C" bool ergo_worker_rlens_load_r32(ergo_worker *w,
                                           const char  *path,
                                           char        *error,
                                           size_t       error_size) {
    if (!w || !path) { set_error(error, error_size, "invalid args"); return false; }
    if (!ergo_rlens_ensure_base(w, error, error_size)) return false;
    ergo_rlens_state *rl = w->rlens;
    ergo_rlens_drain_all(w);
    ergo_rlens_release_r32(rl);

    FILE *fp = fopen(path, "rb");
    if (!fp) { set_error(error, error_size, "cannot open %s", path); return false; }
    uint32_t hdr[4] = {0};
    if (fread(hdr, sizeof(uint32_t), 4u, fp) != 4u ||
        hdr[0] != 0x32335245u /* "ER32" */ || hdr[1] != 1u ||
        hdr[2] == 0u || hdr[2] > 64u || hdr[3] != ERGO_HIDDEN_SIZE) {
        fclose(fp);
        set_error(error, error_size, "invalid ER32 header in %s", path);
        return false;
    }
    const uint32_t rank = hdr[2];
    rl->r32_rank = rank;
    uint16_t *v_tmp = (uint16_t *)malloc((size_t)rank * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    if (!v_tmp) { fclose(fp); set_error(error, error_size, "OOM"); return false; }

    for (uint32_t l = 2u; l < ERGO_LAYER_COUNT; l++) {
        float c_val = 1.0f;
        if (fread(&c_val, sizeof(float), 1u, fp) != 1u ||
            fread(rl->r32_beff[l], sizeof(float), ERGO_ROUTED_EXPERTS_PER_LAYER, fp) != ERGO_ROUTED_EXPERTS_PER_LAYER) {
            free(v_tmp); fclose(fp); ergo_rlens_release_r32(rl);
            set_error(error, error_size, "truncated ER32 bias at layer %u", l);
            return false;
        }
        rl->r32_c[l] = c_val;
        rl->r32_A_host[l] = (float *)malloc((size_t)ERGO_ROUTED_EXPERTS_PER_LAYER * rank * sizeof(float));
        if (!rl->r32_A_host[l] ||
            fread(rl->r32_A_host[l], sizeof(float), (size_t)ERGO_ROUTED_EXPERTS_PER_LAYER * rank, fp)
                != (size_t)ERGO_ROUTED_EXPERTS_PER_LAYER * rank ||
            fread(v_tmp, sizeof(uint16_t), (size_t)rank * ERGO_HIDDEN_SIZE, fp)
                != (size_t)rank * ERGO_HIDDEN_SIZE) {
            free(v_tmp); fclose(fp); ergo_rlens_release_r32(rl);
            set_error(error, error_size, "truncated ER32 factors at layer %u", l);
            return false;
        }
        if (hipMalloc((void **)&rl->r32_V_dev[l], (size_t)rank * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) != hipSuccess ||
            hipMemcpy(rl->r32_V_dev[l], v_tmp, (size_t)rank * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            free(v_tmp); fclose(fp); ergo_rlens_release_r32(rl);
            set_error(error, error_size, "GPU upload failed for ER32 layer %u", l);
            return false;
        }
    }
    free(v_tmp);
    fclose(fp);
    rl->r32_loaded = true;
    return true;
}

extern "C" bool ergo_worker_rlens_configure(ergo_worker             *w,
                                            const ergo_rlens_config *cfg,
                                            char                    *error,
                                            size_t                   error_size) {
    if (!w || !cfg) { set_error(error, error_size, "invalid args"); return false; }
    if (!ergo_rlens_ensure_base(w, error, error_size)) return false;
    ergo_rlens_state *rl = w->rlens;
    ergo_rlens_drain_all(w);
    if (rl->dump_fp) { fclose(rl->dump_fp); rl->dump_fp = nullptr; }

    if (cfg->mode == ERGO_RLENS_R32_D1 && !rl->r32_loaded) {
        set_error(error, error_size, "ERGO_RLENS_R32_D1 requires ergo_worker_rlens_load_r32() first");
        return false;
    }
    if (cfg->mode == ERGO_RLENS_B1B_D1 || cfg->mode == ERGO_RLENS_R32_D1) {
        if (!ergo_rlens_ensure_ring(w, error, error_size)) return false;
    }
    if (cfg->mode == ERGO_RLENS_DUMP_CALIB) {
        if (!cfg->dump_path || !cfg->dump_path[0]) {
            set_error(error, error_size, "DUMP_CALIB requires dump_path");
            return false;
        }
        rl->dump_fp = fopen(cfg->dump_path, "wb");
        if (!rl->dump_fp) {
            set_error(error, error_size, "cannot open dump_path %s", cfg->dump_path);
            return false;
        }
        if (!rl->dump_prev_h) {
            rl->dump_prev_h = (uint16_t *)malloc((size_t)ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        }
        rl->dump_prev_valid = false;
    }
    rl->cfg = *cfg;
    return true;
}

extern "C" void ergo_worker_rlens_reset_stats(ergo_worker *w) {
    if (!w || !w->rlens) return;
    memset(&w->rlens->stats, 0, sizeof(w->rlens->stats));
    w->rlens->shadow_miss_n = 0u;
    w->rlens->shadow_0miss_n = 0u;
}

extern "C" void ergo_worker_rlens_get_stats(const ergo_worker *w, ergo_rlens_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!w || !w->rlens) return;
    ergo_rlens_state *rl = w->rlens;
    *out = rl->stats;
    if (rl->shadow_miss_n > 0u) {
        double *cp = (double *)malloc(rl->shadow_miss_n * sizeof(double));
        if (cp) {
            memcpy(cp, rl->shadow_miss_ms, rl->shadow_miss_n * sizeof(double));
            qsort(cp, rl->shadow_miss_n, sizeof(double), ergo_rlens_cmp_dbl);
            out->shadow_miss_p10_ms = ergo_rlens_pct(cp, rl->shadow_miss_n, 0.10);
            out->shadow_miss_p50_ms = ergo_rlens_pct(cp, rl->shadow_miss_n, 0.50);
            out->shadow_miss_p90_ms = ergo_rlens_pct(cp, rl->shadow_miss_n, 0.90);
            free(cp);
        }
    }
    if (rl->shadow_0miss_n > 0u) {
        double *cp = (double *)malloc(rl->shadow_0miss_n * sizeof(double));
        if (cp) {
            memcpy(cp, rl->shadow_0miss_ms, rl->shadow_0miss_n * sizeof(double));
            qsort(cp, rl->shadow_0miss_n, sizeof(double), ergo_rlens_cmp_dbl);
            out->shadow_0miss_p10_ms = ergo_rlens_pct(cp, rl->shadow_0miss_n, 0.10);
            out->shadow_0miss_p50_ms = ergo_rlens_pct(cp, rl->shadow_0miss_n, 0.50);
            out->shadow_0miss_p90_ms = ergo_rlens_pct(cp, rl->shadow_0miss_n, 0.90);
            free(cp);
        }
    }
}

static bool ergo_rlens_select_and_submit_next(ergo_worker *w,
                                              uint32_t     cur_layer,
                                              bool         cur_had_misses,
                                              bool         hint_already_synced,
                                              char        *error,
                                              size_t       error_size) {
    ergo_rlens_state *rl = w->rlens;
    if (!rl || w->tp_enabled || cur_layer + 1u >= w->active_layers) return true;
    const uint32_t target_layer = cur_layer + 1u;
    const ergo_rlens_mode mode = rl->cfg.mode;
    if (mode != ERGO_RLENS_SHADOW_D1 && mode != ERGO_RLENS_B1B_D1 && mode != ERGO_RLENS_R32_D1) {
        return true;
    }

    const double tw0 = ergo_rlens_now_s();
    if (!hint_already_synced) {
        if (hipEventSynchronize(rl->ev_hint) != hipSuccess) {
            set_error(error, error_size, "Ergo R-Lens hint sync failed at L=%u", cur_layer);
            return false;
        }
    }
    const double t_opp = ergo_rlens_now_s();
    rl->stats.hint_wait_s += (t_opp - tw0);

    if (mode == ERGO_RLENS_SHADOW_D1) {
        rl->pending_layer = target_layer;
        rl->pending_active = true;
        rl->pending_prev_had_misses = cur_had_misses;
        rl->pending_submit_s = t_opp;
        return true;
    }

    /* Score 256 experts: sigmoid(z_hat) + router_bias_host[target_layer] */
    float scores[ERGO_ROUTED_EXPERTS_PER_LAYER];
    const float *bias = rl->router_bias_host[target_layer];
    if (mode == ERGO_RLENS_R32_D1 && rl->r32_loaded) {
        const float c = rl->r32_c[target_layer];
        const float *beff = rl->r32_beff[target_layer];
        const float *A = rl->r32_A_host[target_layer];
        const uint32_t R = rl->r32_rank;
        const float *v = rl->vtmp_host;
        for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
            float dot = 0.0f;
            const float *arow = A + (size_t)e * R;
            for (uint32_t r = 0u; r < R; r++) dot += arow[r] * v[r];
            float z = c * rl->zraw_host[e] + dot + beff[e];
            scores[e] = (1.0f / (1.0f + expf(-z))) + bias[e];
        }
    } else {
        for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
            float z = rl->zraw_host[e];
            scores[e] = (1.0f / (1.0f + expf(-z))) + bias[e];
        }
    }

    /* Find 8th-largest score across all 256 experts */
    float top8[ERGO_EXPERTS_PER_TOKEN];
    for (uint32_t k = 0u; k < ERGO_EXPERTS_PER_TOKEN; k++) top8[k] = -1e30f;
    for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
        float sc = scores[e];
        if (sc > top8[ERGO_EXPERTS_PER_TOKEN - 1u]) {
            uint32_t pos = ERGO_EXPERTS_PER_TOKEN - 1u;
            while (pos > 0u && sc > top8[pos - 1u]) {
                top8[pos] = top8[pos - 1u];
                pos--;
            }
            top8[pos] = sc;
        }
    }
    const float cutoff = top8[ERGO_EXPERTS_PER_TOKEN - 1u] + rl->cfg.tau;

    /* Pick top-1 uncached candidate >= cutoff */
    int32_t best_eid = -1;
    float best_sc = -1e30f;
    const uint16_t target_cache_layer = (uint16_t)(target_layer - 1u);
    for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
        if (scores[e] < cutoff) continue;
        if (ergo_expert_cache_lookup(w->expert_cache, target_cache_layer, (uint16_t)e)
                != ERGO_EXPERT_CACHE_NO_SLOT) {
            continue;
        }
        if (scores[e] > best_sc) {
            best_sc = scores[e];
            best_eid = (int32_t)e;
        }
    }
    if (best_eid < 0) {
        rl->pending_active = false;
        rl->pending_layer = 0u;
        return true;
    }

    ergo_mzg2_span span;
    if (!w->mzg2_store || !ergo_mzg2_store_span(w->mzg2_store, target_layer, (uint32_t)best_eid, &span)) {
        rl->pending_active = false;
        rl->pending_layer = 0u;
        return true;
    }

    const uint16_t bank = (uint16_t)(target_layer & 1u);
    if (!ergo_rlens_drain_bank(rl, bank, error, error_size)) {
        return false;
    }

    uint32_t pbytes = span.bytes;
    const uint32_t cap_bytes = cur_had_misses ? rl->cfg.prefix_bytes_miss : rl->cfg.prefix_bytes_0miss;
    if (cap_bytes > 0u) {
        uint32_t cb = (cap_bytes / 4096u) * 4096u;
        if (cb < 4096u) cb = 4096u;
        pbytes = (cb < span.bytes) ? cb : span.bytes;
    } else if (rl->cfg.prefix_frac > 0.0f && rl->cfg.prefix_frac < 0.999f) {
        pbytes = ((uint32_t)((double)span.bytes * (double)rl->cfg.prefix_frac) / 4096u) * 4096u;
        if (pbytes < 4096u) pbytes = 4096u;
        if (pbytes > span.bytes) pbytes = span.bytes;
    }

    k3_io_request req;
    req.fd = span.direct_fd;
    req.offset = span.offset;
    req.bytes = pbytes;
    req.buffer_index = bank;
    req.user_data = ((uint64_t)target_layer << 16u) | (uint64_t)bank;
    if (!k3_io_uring_submit(rl->pf_ring, &req, 1u, error, error_size)) {
        return false;
    }
    rl->slot_inflight[bank] = true;
    rl->slot_result[bank] = -1;
    rl->slot_udata[bank] = req.user_data;
    rl->pending_layer = target_layer;
    rl->pending_active = true;
    rl->pending_prev_had_misses = cur_had_misses;
    rl->pending_eid = (uint16_t)best_eid;
    rl->pending_bank = bank;
    rl->pending_prefix_bytes = pbytes;
    rl->pending_full_bytes = span.bytes;
    rl->pending_submit_s = ergo_rlens_now_s();
    rl->stats.pf_submit_s += (rl->pending_submit_s - t_opp);
    rl->stats.pf_submitted++;
    rl->stats.pf_prefix_bytes += pbytes;
    if (!cur_had_misses) rl->stats.pf_submitted_0miss_prev++;
    return true;
}

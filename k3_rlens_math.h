#ifndef K3_RLENS_MATH_H
#define K3_RLENS_MATH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    K3_RLENS_MOE_LAYERS      = 92u,
    K3_RLENS_EXPERTS         = 896u,
    K3_RLENS_TOP_K           = 16u,
    K3_RLENS_MAX_QD          = 3u,
    K3_RLENS_R1_MAX_QD       = 2u,
    K3_RLENS_MAX_TOTAL_CANDS = 6u,
    K3_RLENS_CALIB_MAGIC     = 0x4B33524Cu, /* "K3RL" */
    K3_RLENS_CALIB_VER       = 1u,
};

typedef struct {
    float c_d05[K3_RLENS_MOE_LAYERS];
    float b_d05[K3_RLENS_MOE_LAYERS][K3_RLENS_EXPERTS];
    float c_d1[K3_RLENS_MOE_LAYERS];
    float b_d1[K3_RLENS_MOE_LAYERS][K3_RLENS_EXPERTS];
} k3_rlens_calib_table;

typedef struct {
    uint64_t n[2][K3_RLENS_MOE_LAYERS];
    double   sum_x[2][K3_RLENS_MOE_LAYERS][K3_RLENS_EXPERTS];
    double   sum_y[2][K3_RLENS_MOE_LAYERS][K3_RLENS_EXPERTS];
    double   sum_dot[2][K3_RLENS_MOE_LAYERS];
    double   sum_x2[2][K3_RLENS_MOE_LAYERS];
} k3_rlens_calib_accum;

void k3_rlens_calib_table_init_identity(k3_rlens_calib_table *table);
void k3_rlens_calib_accum_reset(k3_rlens_calib_accum *accum);

/* Accumulate one logit pair (raw -> true) for cache_layer in [0, 92).
 * horizon_idx: 0 = Delta=0.5, 1 = Delta=1.0. */
void k3_rlens_calib_accum_add(k3_rlens_calib_accum *accum,
                              uint32_t              horizon_idx,
                              uint32_t              cache_layer,
                              const float          *raw_logits,
                              const float          *true_logits);

/* Solve closed-form logit-space minimum-MSE affine parameters (c_m, b_eff_m). */
void k3_rlens_calib_finalize(const k3_rlens_calib_accum *accum,
                             k3_rlens_calib_table       *table);

/* Atomic save (temp + rename) with header + payload CRC64. */
bool k3_rlens_calib_save(const k3_rlens_calib_table *table,
                         const char                 *path,
                         char                       *error,
                         size_t                      error_size);

/* Fail-closed load validating magic, version, geometry, size, and CRC64. */
bool k3_rlens_calib_load(k3_rlens_calib_table *table,
                         const char           *path,
                         char                 *error,
                         size_t                error_size);

/*
 * Score all 896 experts using sigmoid(c * raw[e] + b_eff[e]) + router_bias[e],
 * find the 16th-largest score across all experts (cached + uncached), and pick
 * up to `qd` (1..K3_RLENS_MAX_TOTAL_CANDS) uncached experts with
 * (score - kth) >= tau in descending score order (tie-breaking by ascending
 * expert ID).
 *
 * `b_eff` may be NULL (zero-calibration B1a mode).
 */
uint32_t k3_rlens_select_candidates(const float   *raw_logits,
                                    float          c,
                                    const float   *b_eff,
                                    const float   *router_bias,
                                    const uint8_t *resident_bitmap,
                                    uint32_t       qd,
                                    float          tau,
                                    uint16_t      *out_ids);

typedef struct {
    const char *mode_env;
    const char *qd_env;
    const char *r1_qd_env;
    const char *tau_env;
    const char *tau_kda_env;
    const char *tau_dsa_env;
    const char *fire_env;
    const char *l1_env;
    const char *btau_env;
    const char *r1_first_env;
    bool        ep_enabled;
    bool        ep_r1_has_mzg2;
    bool        ep_r1_has_prefetch;
} k3_rlens_env_inputs;

typedef struct {
    bool        enabled;
    uint32_t    mode_id; /* 0=OFF, 2=B1A_D05, 3=R0_D05, 4=R0_D1, 5=B1B_D1 */
    uint32_t    qd;
    uint32_t    r1_qd;
    uint32_t    eff_r1_qd;
    float       tau_kda;
    float       tau_dsa;
    uint32_t    fire_at_inflight;
    bool        skip_attnres_boundary;
    bool        d05_layer1_fallback;
    float       d05_boundary_tau;
    bool        r1_first;
    bool        needs_calib;
    bool        explicit_qd_override;
    const char *reason;
} k3_rlens_env_selection;

/*
 * Resolve MOONSHINE_RLENS_* environment variables and negotiated EP=2 peer
 * capabilities into an effective policy. On EP=2 peers lacking
 * K3_TP_CAP_R1_PREFETCH (or MZG2), r0_d1 fails safe to OFF unless the caller
 * explicitly overrides QD/R1_QD, preserving the strict <=1.02x read cap.
 */
bool k3_rlens_resolve_env_policy(const k3_rlens_env_inputs *in,
                                 k3_rlens_env_selection    *out,
                                 char                      *error,
                                 size_t                     error_size);

#ifdef __cplusplus
}
#endif

#endif

#include "k3_rlens_math.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rlens_err(char *error, size_t error_size, const char *msg) {
    if (error && error_size) {
        snprintf(error, error_size, "%s", msg);
    }
}

/* Standard ECMA-182 CRC64 (poly 0x42F0E1EBA9EA3693) */
static uint64_t rlens_crc64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t crc = UINT64_C(0xFFFFFFFFFFFFFFFF);
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint64_t)p[i] << 56;
        for (int b = 0; b < 8; b++) {
            if (crc & (UINT64_C(1) << 63)) {
                crc = (crc << 1) ^ UINT64_C(0x42F0E1EBA9EA3693);
            } else {
                crc <<= 1;
            }
        }
    }
    return crc ^ UINT64_C(0xFFFFFFFFFFFFFFFF);
}

void k3_rlens_calib_table_init_identity(k3_rlens_calib_table *table) {
    if (!table) return;
    memset(table, 0, sizeof(*table));
    for (uint32_t m = 0u; m < K3_RLENS_MOE_LAYERS; m++) {
        table->c_d05[m] = 1.0f;
        table->c_d1[m] = 1.0f;
    }
}

void k3_rlens_calib_accum_reset(k3_rlens_calib_accum *accum) {
    if (!accum) return;
    memset(accum, 0, sizeof(*accum));
}

void k3_rlens_calib_accum_add(k3_rlens_calib_accum *accum,
                              uint32_t              horizon_idx,
                              uint32_t              cache_layer,
                              const float          *raw_logits,
                              const float          *true_logits) {
    if (!accum || horizon_idx >= 2u || cache_layer >= K3_RLENS_MOE_LAYERS ||
        !raw_logits || !true_logits) {
        return;
    }
    accum->n[horizon_idx][cache_layer]++;
    double *sx = accum->sum_x[horizon_idx][cache_layer];
    double *sy = accum->sum_y[horizon_idx][cache_layer];
    double dot = 0.0;
    double x2 = 0.0;
    for (uint32_t e = 0u; e < K3_RLENS_EXPERTS; e++) {
        const double xv = (double)raw_logits[e];
        const double yv = (double)true_logits[e];
        sx[e] += xv;
        sy[e] += yv;
        dot += xv * yv;
        x2 += xv * xv;
    }
    accum->sum_dot[horizon_idx][cache_layer] += dot;
    accum->sum_x2[horizon_idx][cache_layer] += x2;
}

static void solve_horizon(const k3_rlens_calib_accum *accum,
                          uint32_t                    h,
                          float                      *c_out,
                          float                     (*b_out)[K3_RLENS_EXPERTS]) {
    for (uint32_t m = 0u; m < K3_RLENS_MOE_LAYERS; m++) {
        const uint64_t n = accum->n[h][m];
        if (n < 2u) {
            c_out[m] = 1.0f;
            memset(b_out[m], 0, K3_RLENS_EXPERTS * sizeof(float));
            continue;
        }
        const double inv_n = 1.0 / (double)n;
        double mean_dot = 0.0;
        double mean_x2 = 0.0;
        for (uint32_t e = 0u; e < K3_RLENS_EXPERTS; e++) {
            const double mx = accum->sum_x[h][m][e] * inv_n;
            const double my = accum->sum_y[h][m][e] * inv_n;
            mean_dot += mx * my;
            mean_x2 += mx * mx;
        }
        const double cov = accum->sum_dot[h][m] - (double)n * mean_dot;
        const double var = accum->sum_x2[h][m] - (double)n * mean_x2;
        const double c = (var > 1e-6) ? (cov / var) : 1.0;
        c_out[m] = (float)c;
        for (uint32_t e = 0u; e < K3_RLENS_EXPERTS; e++) {
            const double mx = accum->sum_x[h][m][e] * inv_n;
            const double my = accum->sum_y[h][m][e] * inv_n;
            b_out[m][e] = (float)(my - c * mx);
        }
    }
}

void k3_rlens_calib_finalize(const k3_rlens_calib_accum *accum,
                             k3_rlens_calib_table       *table) {
    if (!accum || !table) return;
    solve_horizon(accum, 0u, table->c_d05, table->b_d05);
    solve_horizon(accum, 1u, table->c_d1, table->b_d1);
}

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t layers;
    uint32_t experts;
    uint64_t payload_crc64;
} rlens_file_hdr;

bool k3_rlens_calib_save(const k3_rlens_calib_table *table,
                         const char                 *path,
                         char                       *error,
                         size_t                      error_size) {
    if (error && error_size) error[0] = '\0';
    if (!table || !path || !path[0]) {
        rlens_err(error, error_size, "invalid k3_rlens_calib_save arguments");
        return false;
    }
    const size_t path_len = strlen(path);
    char *tmp_path = (char *)malloc(path_len + 16u);
    if (!tmp_path) {
        rlens_err(error, error_size, "OOM allocating calib temp path");
        return false;
    }
    snprintf(tmp_path, path_len + 16u, "%s.tmp", path);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        if (error && error_size) {
            snprintf(error, error_size, "cannot open %s for write: %s", tmp_path, strerror(errno));
        }
        free(tmp_path);
        return false;
    }
    rlens_file_hdr hdr;
    hdr.magic = K3_RLENS_CALIB_MAGIC;
    hdr.version = K3_RLENS_CALIB_VER;
    hdr.layers = K3_RLENS_MOE_LAYERS;
    hdr.experts = K3_RLENS_EXPERTS;
    hdr.payload_crc64 = rlens_crc64(table, sizeof(*table));

    bool ok = (fwrite(&hdr, sizeof(hdr), 1u, fp) == 1u) &&
              (fwrite(table, sizeof(*table), 1u, fp) == 1u) &&
              (fflush(fp) == 0);
    if (fclose(fp) != 0) ok = false;
    if (!ok) {
        remove(tmp_path);
        rlens_err(error, error_size, "short write saving R-Lens calibration file");
        free(tmp_path);
        return false;
    }
    if (rename(tmp_path, path) != 0) {
        if (error && error_size) {
            snprintf(error, error_size, "rename %s -> %s failed: %s", tmp_path, path, strerror(errno));
        }
        remove(tmp_path);
        free(tmp_path);
        return false;
    }
    free(tmp_path);
    return true;
}

bool k3_rlens_calib_load(k3_rlens_calib_table *table,
                         const char           *path,
                         char                 *error,
                         size_t                error_size) {
    if (error && error_size) error[0] = '\0';
    if (!table || !path || !path[0]) {
        rlens_err(error, error_size, "invalid k3_rlens_calib_load arguments");
        return false;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (error && error_size) {
            snprintf(error, error_size, "cannot open R-Lens calib %s: %s", path, strerror(errno));
        }
        return false;
    }
    rlens_file_hdr hdr;
    if (fread(&hdr, sizeof(hdr), 1u, fp) != 1u) {
        fclose(fp);
        rlens_err(error, error_size, "truncated R-Lens calibration header");
        return false;
    }
    if (hdr.magic != K3_RLENS_CALIB_MAGIC || hdr.version != K3_RLENS_CALIB_VER ||
        hdr.layers != K3_RLENS_MOE_LAYERS || hdr.experts != K3_RLENS_EXPERTS) {
        fclose(fp);
        rlens_err(error, error_size, "invalid R-Lens calibration header or geometry mismatch");
        return false;
    }
    k3_rlens_calib_table *tmp = (k3_rlens_calib_table *)malloc(sizeof(*tmp));
    if (!tmp) {
        fclose(fp);
        rlens_err(error, error_size, "OOM reading R-Lens calibration table");
        return false;
    }
    uint8_t extra = 0u;
    const bool read_ok = (fread(tmp, sizeof(*tmp), 1u, fp) == 1u) &&
                         (fread(&extra, 1u, 1u, fp) == 0u) &&
                         feof(fp);
    fclose(fp);
    if (!read_ok) {
        free(tmp);
        rlens_err(error, error_size, "R-Lens calibration file size mismatch");
        return false;
    }
    const uint64_t got_crc = rlens_crc64(tmp, sizeof(*tmp));
    if (got_crc != hdr.payload_crc64) {
        free(tmp);
        rlens_err(error, error_size, "R-Lens calibration CRC64 checksum mismatch");
        return false;
    }
    *table = *tmp;
    free(tmp);
    return true;
}

uint32_t k3_rlens_select_candidates(const float   *raw_logits,
                                    float          c,
                                    const float   *b_eff,
                                    const float   *router_bias,
                                    const uint8_t *resident_bitmap,
                                    uint32_t       qd,
                                    float          tau,
                                    uint16_t      *out_ids) {
    if (!raw_logits || !router_bias || !resident_bitmap || !out_ids || qd == 0u) {
        return 0u;
    }
    if (qd > K3_RLENS_MAX_TOTAL_CANDS) qd = K3_RLENS_MAX_TOTAL_CANDS;

    float scores[K3_RLENS_EXPERTS];
    float top16[K3_RLENS_TOP_K];
    for (uint32_t k = 0u; k < K3_RLENS_TOP_K; k++) top16[k] = -1e30f;

    for (uint32_t e = 0u; e < K3_RLENS_EXPERTS; e++) {
        const float z = c * raw_logits[e] + (b_eff ? b_eff[e] : 0.0f);
        const float s = (1.0f / (1.0f + expf(-z))) + router_bias[e];
        scores[e] = s;
        if (s > top16[K3_RLENS_TOP_K - 1u]) {
            uint32_t pos = K3_RLENS_TOP_K - 1u;
            while (pos > 0u && s > top16[pos - 1u]) {
                top16[pos] = top16[pos - 1u];
                pos--;
            }
            top16[pos] = s;
        }
    }

    const float thresh = top16[K3_RLENS_TOP_K - 1u] + tau;
    uint16_t best_id[K3_RLENS_MAX_TOTAL_CANDS];
    float    best_sc[K3_RLENS_MAX_TOTAL_CANDS];
    for (uint32_t j = 0u; j < qd; j++) {
        best_id[j] = 0xFFFFu;
        best_sc[j] = -1e30f;
    }

    for (uint32_t e = 0u; e < K3_RLENS_EXPERTS; e++) {
        if (resident_bitmap[e]) continue;
        const float s = scores[e];
        if (s < thresh) continue;
        if (s > best_sc[qd - 1u]) {
            uint32_t pos = qd - 1u;
            while (pos > 0u && s > best_sc[pos - 1u]) {
                best_sc[pos] = best_sc[pos - 1u];
                best_id[pos] = best_id[pos - 1u];
                pos--;
            }
            best_sc[pos] = s;
            best_id[pos] = (uint16_t)e;
        }
    }

    uint32_t count = 0u;
    for (uint32_t j = 0u; j < qd; j++) {
        if (best_id[j] == 0xFFFFu) break;
        out_ids[count++] = best_id[j];
    }
    return count;
}

#include "ling33_architecture.h"
#include "ling33_dspark.h"

#include <hip/hip_runtime.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static float prng(uint64_t &st)
{
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((st >> 40u) & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * 2.0f - 1.0f;
}

static void run_one(const char *pack_path,
                    const uint16_t *d_lm_head,
                    const float *mask_emb,
                    const float *anchor_emb,
                    const float *d_target_feat,
                    uint32_t out_toks[5],
                    float out_conf[5])
{
    char err[256] = {};
    hipStream_t stream = nullptr;
    assert(hipStreamCreate(&stream) == hipSuccess);

    ling33_dspark *d = nullptr;
    if (!ling33_dspark_create(&d, pack_path, d_lm_head, mask_emb, stream, err, sizeof err)) {
        std::fprintf(stderr, "ling33_dspark_create(%s) failed: %s\n", pack_path, err);
        std::exit(1);
    }

    assert(ling33_dspark_inject(d, d_target_feat, 0u, 32u, err, sizeof err));
    assert(ling33_dspark_injected_pos(d) == 32u);

    ling33_dspark_snapshot *snap = nullptr;
    assert(ling33_dspark_save_snapshot(d, &snap, err, sizeof err));

    uint32_t n_emit = 0u;
    double ms1 = 0.0, ms2 = 0.0;
    assert(ling33_dspark_draft(d, 14455u, anchor_emb, 32u, 5u, 0.0f, out_toks, &n_emit, out_conf, &ms1, err, sizeof err));
    assert(n_emit == 5u);
    for (int i = 0; i < 5; ++i) {
        assert(out_toks[i] < LING33_VOCAB_SIZE);
        assert(std::isfinite(out_conf[i]) && out_conf[i] >= 0.0f && out_conf[i] <= 1.0f);
    }

    /* Inject extra tokens, restore snapshot, and verify bit-exact draft parity! */
    assert(ling33_dspark_inject(d, d_target_feat, 32u, 8u, err, sizeof err));
    assert(ling33_dspark_restore_snapshot(d, snap, err, sizeof err));
    assert(ling33_dspark_injected_pos(d) == 32u);

    uint32_t toks2[5] = {};
    float conf2[5] = {};
    assert(ling33_dspark_draft(d, 14455u, anchor_emb, 32u, 5u, 0.0f, toks2, &n_emit, conf2, &ms2, err, sizeof err));
    assert(n_emit == 5u);
    for (int i = 0; i < 5; ++i) {
        assert(toks2[i] == out_toks[i]);
        assert(std::isfinite(conf2[i]) && std::memcmp(&conf2[i], &out_conf[i], sizeof(float)) == 0);
    }

    /* SWA-2048 ring-wraparound snapshot/restore regression test:
     * Fill full 2048-row ring, snapshot, advance 8 rows overwriting ring slots [0..7],
     * restore and immediately destroy snapshot, then verify bit-exact draft parity. */
    ling33_dspark_reset(d);
    for (uint32_t p = 0u; p < 2048u; p += 32u) {
        assert(ling33_dspark_inject(d, d_target_feat, p, 32u, err, sizeof err));
    }
    assert(ling33_dspark_injected_pos(d) == 2048u);
    ling33_dspark_snapshot *wrap_snap = nullptr;
    assert(ling33_dspark_save_snapshot(d, &wrap_snap, err, sizeof err));
    uint32_t wrap_toks[5] = {};
    float wrap_conf[5] = {};
    assert(ling33_dspark_draft(d, 14455u, anchor_emb, 2048u, 5u, 0.0f, wrap_toks, &n_emit, wrap_conf, &ms2, err, sizeof err));
    assert(n_emit == 5u);
    /* Overwrite wrapped ring slots [0..7] with distinct positions 2048..2055 */
    assert(ling33_dspark_inject(d, d_target_feat, 2048u, 8u, err, sizeof err));
    assert(ling33_dspark_injected_pos(d) == 2056u);
    assert(ling33_dspark_restore_snapshot(d, wrap_snap, err, sizeof err));
    ling33_dspark_snapshot_destroy(wrap_snap);
    assert(ling33_dspark_injected_pos(d) == 2048u);
    uint32_t wrap_toks2[5] = {};
    float wrap_conf2[5] = {};
    assert(ling33_dspark_draft(d, 14455u, anchor_emb, 2048u, 5u, 0.0f, wrap_toks2, &n_emit, wrap_conf2, &ms2, err, sizeof err));
    assert(n_emit == 5u);
    for (int i = 0; i < 5; ++i) {
        assert(wrap_toks2[i] == wrap_toks[i]);
        assert(std::isfinite(wrap_conf2[i]) && std::memcmp(&wrap_conf2[i], &wrap_conf[i], sizeof(float)) == 0);
    }
    /* Restore back to pos=32 snapshot for warm timing */
    assert(ling33_dspark_restore_snapshot(d, snap, err, sizeof err));
    assert(ling33_dspark_injected_pos(d) == 32u);

    /* Warm timing over 5 rounds */
    double tot_ms = 0.0;
    for (int r = 0; r < 5; ++r) {
        double ms = 0.0;
        assert(ling33_dspark_draft(d, 14455u, anchor_emb, 32u, 5u, 0.0f, toks2, &n_emit, conf2, &ms, err, sizeof err));
        tot_ms += ms;
    }

    std::printf("  [%s] fmt=%s | draft B=5 avg=%.2f ms/rnd | rollback=BIT-EXACT | toks=[%u,%u,%u,%u,%u] conf=[%.3f,%.3f,%.3f,%.3f,%.3f]\n",
                pack_path, ling33_dspark_is_mxfp4(d) ? "mxfp4" : "bf16",
                tot_ms / 5.0,
                out_toks[0], out_toks[1], out_toks[2], out_toks[3], out_toks[4],
                out_conf[0], out_conf[1], out_conf[2], out_conf[3], out_conf[4]);

    ling33_dspark_snapshot_destroy(snap);
    ling33_dspark_destroy(d);
    (void)hipStreamDestroy(stream);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <dspark-mxfp4.ling33> [dspark-bf16.ling33]\n", argv[0]);
        return 2;
    }
    uint64_t rng = 20261229ULL;
    std::vector<uint16_t> lm_head(static_cast<size_t>(LING33_VOCAB_SIZE) * 4096u);
    for (auto &v : lm_head) v = f32_to_bf16(prng(rng) * 0.02f);
    std::vector<float> mask_emb(4096u), anchor_emb(4096u), feat(32u * 12288u);
    for (auto &v : mask_emb)   v = prng(rng) * 0.1f;
    for (auto &v : anchor_emb) v = prng(rng) * 0.1f;
    for (auto &v : feat)       v = prng(rng) * 0.15f;

    uint16_t *d_lm = nullptr;
    float *d_feat = nullptr;
    assert(hipMalloc(&d_lm, lm_head.size() * 2u) == hipSuccess);
    assert(hipMalloc(&d_feat, feat.size() * 4u) == hipSuccess);
    assert(hipMemcpy(d_lm, lm_head.data(), lm_head.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_feat, feat.data(), feat.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);

    std::puts("=== test_ling33_dspark ===");
    uint32_t t1[5], t2[5];
    float c1[5], c2[5];
    run_one(argv[1], d_lm, mask_emb.data(), anchor_emb.data(), d_feat, t1, c1);
    if (argc >= 3) {
        run_one(argv[2], d_lm, mask_emb.data(), anchor_emb.data(), d_feat, t2, c2);
        int exact_tok = 0;
        float max_cdiff = 0.0f;
        for (int i = 0; i < 5; ++i) {
            if (t1[i] == t2[i]) exact_tok++;
            max_cdiff = std::max(max_cdiff, std::fabs(c1[i] - c2[i]));
        }
        std::printf("  MXFP4 vs BF16 agreement (synthetic LM head): %d/5 tokens, max_conf_diff=%.4f\n",
                    exact_tok, max_cdiff);
    }

    (void)hipFree(d_lm);
    (void)hipFree(d_feat);
    std::puts("test_ling33_dspark: ALL PASSED");
    return 0;
}

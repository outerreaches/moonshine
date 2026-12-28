#include "hy41_architecture.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static int test_layer_topology(void)
{
    const uint32_t expected_dsa[HY41_DSA_LAYER_COUNT] = {
        0u, 1u, 5u, 9u, 13u, 17u, 21u, 25u, 29u, 33u, 37u, 41u
    };
    uint32_t dsa_cnt = 0u, swa_cnt = 0u;
    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        bool want_dsa = false;
        for (uint32_t i = 0u; i < HY41_DSA_LAYER_COUNT; ++i) {
            if (expected_dsa[i] == l) { want_dsa = true; break; }
        }
        CHECK(hy41_layer_is_dsa(l) == want_dsa, "DSA pattern mismatch");
        CHECK(hy41_layer_is_swa(l) == !want_dsa, "SWA pattern mismatch");
        CHECK(hy41_layer_is_dense(l) == (l == 0u), "dense layer mismatch");
        CHECK(hy41_layer_num_heads(l) == (want_dsa ? 32u : 64u), "head count mismatch");
        CHECK(fabsf(hy41_layer_rope_theta(l) - (want_dsa ? 10000000.0f : 10000.0f)) < 1e-3f,
              "rope theta mismatch");
        if (want_dsa) {
            CHECK(hy41_layer_dsa_slot(l) == (int32_t)dsa_cnt, "dsa slot mismatch");
            CHECK(hy41_layer_swa_slot(l) == -1, "swa slot should be -1 on DSA");
            dsa_cnt++;
        } else {
            CHECK(hy41_layer_swa_slot(l) == (int32_t)swa_cnt, "swa slot mismatch");
            CHECK(hy41_layer_dsa_slot(l) == -1, "dsa slot should be -1 on SWA");
            swa_cnt++;
        }
    }
    CHECK(dsa_cnt == HY41_DSA_LAYER_COUNT, "expected 12 DSA layers");
    CHECK(swa_cnt == HY41_SWA_LAYER_COUNT, "expected 30 SWA layers");
    CHECK(!hy41_layer_is_dsa(42u) && !hy41_layer_is_swa(42u), "OOB layer check");
    CHECK(hy41_layer_num_heads(42u) == 0u, "OOB head count");

    /* Engram slots */
    const uint32_t elayers[4] = { 1u, 11u, 21u, 31u };
    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        int32_t want = -1;
        for (uint32_t i = 0u; i < 4u; ++i) if (elayers[i] == l) want = (int32_t)i;
        CHECK(hy41_layer_engram_slot(l) == want, "engram slot mismatch");
    }

    /* DFly2.1 target KV layers */
    const int32_t dfly_kv[5] = { 25, 29, 33, 37, 41 };
    for (uint32_t i = 0u; i < 5u; ++i) {
        CHECK(hy41_dfly_target_kv_layer(i) == dfly_kv[i], "dfly target kv layer mismatch");
        CHECK(hy41_layer_is_dsa((uint32_t)dfly_kv[i]), "dfly target kv layer must be DSA");
    }
    CHECK(hy41_dfly_target_kv_layer(5u) == -1, "dfly OOB");

    /* Dead Engram tokens */
    CHECK(hy41_token_is_engram_dead(HY41_ENGRAM_PAD_ID), "pad must be dead");
    CHECK(hy41_token_is_engram_dead(HY41_TOKEN_IMAGE_PAD), "image_pad must be dead");
    CHECK(hy41_token_is_engram_dead(HY41_TOKEN_VIDEO_PAD), "video_pad must be dead");
    CHECK(hy41_token_is_engram_dead(HY41_VOCAB_SIZE), "OOV must be dead");
    CHECK(!hy41_token_is_engram_dead(42u), "ordinary token must not be dead");
    return 0;
}

static int test_engram_hasher(void)
{
    hy41_engram_meta meta;
    hy41_engram_meta_init_defaults(&meta);

    /* Verify exact prime sums across all 4 Engram layers. */
    CHECK(meta.layer_rows[0] == HY41_ENGRAM_L1_ROWS, "L1 row count");
    CHECK(meta.layer_rows[1] == HY41_ENGRAM_L11_ROWS, "L11 row count");
    CHECK(meta.layer_rows[2] == HY41_ENGRAM_L21_ROWS, "L21 row count");
    CHECK(meta.layer_rows[3] == HY41_ENGRAM_L31_ROWS, "L31 row count");
    CHECK(meta.layer_rows[0] + meta.layer_rows[1] + meta.layer_rows[2] + meta.layer_rows[3] ==
          HY41_ENGRAM_TOTAL_ROWS, "total Engram rows mismatch");

    /* Set non-trivial token_map & multipliers (matching PCG64 odd multipliers). */
    for (uint32_t i = 0u; i < HY41_VOCAB_SIZE; ++i) meta.token_map[i] = (int32_t)((i * 7u + 3u) % 60000u);
    meta.compressed_pad_id = (uint32_t)meta.token_map[HY41_ENGRAM_PAD_ID];
    const uint64_t mults[4][3] = {
        { UINT64_C(62742304940187), UINT64_C(30423196829293), UINT64_C(18572685455693) },
        { UINT64_C(11111111111111), UINT64_C(22222222222223), UINT64_C(33333333333335) },
        { UINT64_C(44444444444447), UINT64_C(55555555555559), UINT64_C(66666666666661) },
        { UINT64_C(77777777777773), UINT64_C(88888888888885), UINT64_C(99999999999997) }
    };
    memcpy(meta.multipliers, mults, sizeof mults);

    const uint32_t seq[7] = { 10u, 20u, 30u, HY41_ENGRAM_PAD_ID, 40u, HY41_TOKEN_IMAGE_PAD, 50u };
    int64_t full_out[7 * 4 * 16];
    hy41_engram_hash_batch(&meta, seq, NULL, 0u, 7u, NULL, full_out, NULL);

    /* Verify dead tokens produce all -1, valid tokens stay within [offset, offset + prime). */
    for (uint32_t t = 0u; t < 7u; ++t) {
        const bool dead = (t == 3u || t == 5u);
        for (uint32_t el = 0u; el < 4u; ++el) {
            for (uint32_t c = 0u; c < 16u; ++c) {
                const int64_t id = full_out[(t * 4u + el) * 16u + c];
                if (dead) {
                    CHECK(id == -1, "dead token must emit -1");
                } else {
                    const int64_t lo = (int64_t)meta.offsets[el][c];
                    const int64_t hi = lo + (int64_t)meta.primes[el][c];
                    CHECK(id >= lo && id < hi, "valid hash ID out of head range");
                }
            }
        }
    }

    /* Verify hand-computed exact hash for token t=2 (pos=2: cur=30, prev1=20, prev2=10) on layer 0. */
    {
        const uint64_t p0 = (uint64_t)meta.token_map[30] * mults[0][0];
        const uint64_t p1 = (uint64_t)meta.token_map[20] * mults[0][1];
        const uint64_t p2 = (uint64_t)meta.token_map[10] * mults[0][2];
        const uint64_t h2 = p0 ^ p1;
        const uint64_t h3 = h2 ^ p2;
        for (uint32_t h = 0u; h < 8u; ++h) {
            const int64_t want2 = (int64_t)((h2 % meta.primes[0][h]) + meta.offsets[0][h]);
            const int64_t want3 = (int64_t)((h3 % meta.primes[0][8u + h]) + meta.offsets[0][8u + h]);
            CHECK(full_out[(2u * 4u + 0u) * 16u + h]      == want2, "exact 2-gram hash mismatch");
            CHECK(full_out[(2u * 4u + 0u) * 16u + 8u + h] == want3, "exact 3-gram hash mismatch");
        }
    }

    /* Verify chunked prefill (3 tokens) + 1-by-1 decode (4 tokens) matches single-shot bit-for-bit! */
    int64_t inc_out[7 * 4 * 16];
    uint32_t hist[2] = { 0u, 0u };
    hy41_engram_hash_batch(&meta, seq, NULL, 0u, 3u, NULL, inc_out, hist);
    CHECK(hist[0] == 20u && hist[1] == 30u, "history after 3-tok chunk");
    for (uint32_t t = 3u; t < 7u; ++t) {
        uint32_t next_hist[2];
        hy41_engram_hash_batch(&meta, &seq[t], NULL, t, 1u, hist, inc_out + (size_t)t * 64u, next_hist);
        hist[0] = next_hist[0];
        hist[1] = next_hist[1];
    }
    CHECK(memcmp(full_out, inc_out, sizeof full_out) == 0,
          "incremental chunk+decode Engram hash must match single-shot bit-for-bit");
    return 0;
}

static int test_pack_container(void)
{
    char path[128];
    snprintf(path, sizeof path, "/tmp/test_hy41_pack_%d.hy41", (int)getpid());

    /* Write a minimal valid HY41PACK file with 2 tensors (BF16 + I32). */
    hy41_pack_header hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, HY41_PACK_MAGIC, 8u);
    hdr.version      = HY41_PACK_VERSION;
    hdr.role         = HY41_PACK_ROLE_STATIC;
    hdr.tensor_count = 2u;
    hdr.flags        = HY41_PACK_FLAG_INT4_EXPERTS | HY41_PACK_FLAG_FP8_ATTN;
    hdr.data_offset  = 4096u;
    hdr.total_bytes  = 4096u * 3u;

    hy41_pack_tensor ents[2];
    memset(ents, 0, sizeof ents);
    snprintf(ents[0].name, sizeof ents[0].name, "t0");
    ents[0].dtype = HY41_DTYPE_BF16; ents[0].ndim = 2u;
    ents[0].shape[0] = 4u; ents[0].shape[1] = 8u;
    ents[0].offset = 4096u; ents[0].nbytes = 64u;

    snprintf(ents[1].name, sizeof ents[1].name, "t1");
    ents[1].dtype = HY41_DTYPE_Q8_0; ents[1].ndim = 2u;
    ents[1].shape[0] = 2u; ents[1].shape[1] = 96u;
    ents[1].offset = 8192u; ents[1].nbytes = 2u * 102u;

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "fopen temp pack");
    CHECK(fwrite(&hdr, 1u, sizeof hdr, fp) == sizeof hdr, "write hdr");
    CHECK(fwrite(ents, 1u, sizeof ents, fp) == sizeof ents, "write ents");
    fseek(fp, (long)hdr.total_bytes - 1L, SEEK_SET);
    fputc(0, fp);
    fclose(fp);

    hy41_pack_file pf;
    char err[256];
    CHECK(hy41_pack_open(&pf, path, true, false, err, sizeof err), err);
    CHECK(pf.header.tensor_count == 2u, "tensor count");
    const hy41_pack_tensor *t0 = hy41_pack_find(&pf, "t0");
    const hy41_pack_tensor *t1 = hy41_pack_find(&pf, "t1");
    CHECK(t0 != NULL && t0->nbytes == 64u, "find t0");
    CHECK(t1 != NULL && t1->nbytes == 204u, "find t1 (Q8_0)");
    CHECK(hy41_pack_find(&pf, "missing") == NULL, "missing returns NULL");
    /* Full static validation must fail closed on incomplete pack. */
    CHECK(!hy41_pack_validate_static(&pf, true, err, sizeof err), "incomplete static must fail");
    hy41_pack_close(&pf);

    /* Corrupt magic -> must fail closed. */
    fp = fopen(path, "r+b");
    CHECK(fp != NULL, "reopen pack");
    fseek(fp, 0L, SEEK_SET);
    fputc('X', fp);
    fclose(fp);
    CHECK(!hy41_pack_open(&pf, path, false, false, err, sizeof err), "bad magic must fail");

    unlink(path);
    return 0;
}

static int test_memory_budgets(void)
{
    const uint64_t gib = UINT64_C(1024) * 1024u * 1024u;
    hy41_memory_budget b;

    /* Shared prefill chunk normalization must agree across worker and budget estimator. */
    CHECK(hy41_normalize_prefill_chunk(0u)    == 512u,  "chunk=0 normalizes to 512");
    CHECK(hy41_normalize_prefill_chunk(1u)    == 1u,    "chunk=1 preserved");
    CHECK(hy41_normalize_prefill_chunk(7u)    == 7u,    "chunk=7 preserved");
    CHECK(hy41_normalize_prefill_chunk(512u)  == 512u,  "chunk=512 preserved");
    CHECK(hy41_normalize_prefill_chunk(1024u) == 1024u, "chunk=1024 preserved");
    CHECK(hy41_normalize_prefill_chunk(1025u) == 512u,  "chunk>1024 normalizes to 512");
    CHECK(hy41_normalize_prefill_chunk(2048u) == 512u,  "chunk=2048 normalizes to 512");

    /* SWA ring capacity must prevent overwrite across simultaneous chunk writes. */
    CHECK(hy41_swa_ring_capacity(0u)    == 1023u, "default chunk=512 -> 1023 SWA rows");
    CHECK(hy41_swa_ring_capacity(1u)    == 528u,  "chunk=1 keeps 528 SWA rows");
    CHECK(hy41_swa_ring_capacity(16u)   == 528u,  "chunk=16 keeps 528 SWA rows");
    CHECK(hy41_swa_ring_capacity(17u)   == 528u,  "chunk=17 fits in 528 SWA rows");
    CHECK(hy41_swa_ring_capacity(18u)   == 529u,  "chunk=18 needs 529 SWA rows");
    CHECK(hy41_swa_ring_capacity(512u)  == 1023u, "chunk=512 needs 1023 SWA rows");
    CHECK(hy41_swa_ring_capacity(1024u) == 1535u, "chunk=1024 needs 1535 SWA rows");
    CHECK(hy41_swa_ring_capacity(1025u) == 1023u, "chunk>1024 uses normalized 512 -> 1023 SWA rows");
    CHECK(hy41_swa_ring_capacity(2048u) == 1023u, "chunk=2048 matches worker normalized 1023 SWA rows");

    /* Hy4.1-flash-INT4 + DFly2.1 + 1M context on 128 GiB Strix Halo must fit! */
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT4_NATIVE, false, 1048576u, 1u, 0u,
                                      true, false, 128u * gib, &b), "budget 128G 1M");
    CHECK(b.experts_bytes == HY41_INT4_ALL_EXPERTS_BYTES, "INT4 expert bytes exact");
    CHECK(b.engram_ssd_bytes == HY41_ENGRAM_TOTAL_BF16_BYTES, "BF16 engram bytes exact");
    CHECK(b.swa_cache_bytes == UINT64_C(1023) * HY41_SWA_LAYER_COUNT * HY41_KV_CACHE_DIM * 2u,
          "default SWA cache bytes must match 1023 rows");
    CHECK(b.fits_target_ram, "INT4 + DFly + 1M KV must fit 128 GiB");

    /* Chunk-size scaling & >1024 normalization in SWA cache estimate. */
    hy41_memory_budget b_c16, b_c512, b_c1024, b_c2048;
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT4_NATIVE, false, 131072u, 4u, 16u,
                                      true, false, 192u * gib, &b_c16), "budget chunk=16");
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT4_NATIVE, false, 131072u, 4u, 512u,
                                      true, false, 192u * gib, &b_c512), "budget chunk=512");
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT4_NATIVE, false, 131072u, 4u, 1024u,
                                      true, false, 192u * gib, &b_c1024), "budget chunk=1024");
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT4_NATIVE, false, 131072u, 4u, 2048u,
                                      true, false, 192u * gib, &b_c2048), "budget chunk=2048");
    CHECK(b_c16.swa_cache_bytes   == UINT64_C(4) * 528u  * HY41_SWA_LAYER_COUNT * HY41_KV_CACHE_DIM * 2u,
          "chunk=16 SWA bytes");
    CHECK(b_c1024.swa_cache_bytes == UINT64_C(4) * 1535u * HY41_SWA_LAYER_COUNT * HY41_KV_CACHE_DIM * 2u,
          "chunk=1024 SWA bytes");
    CHECK(b_c2048.swa_cache_bytes == b_c512.swa_cache_bytes,
          "chunk=2048 must match worker fallback chunk=512 SWA bytes");

    /* Hy4.1-flash-INT4 + DFly2.1 + 4x 1M slots on 192 GiB Gorgon must fit! */
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT4_NATIVE, true, 1048576u, 4u, 512u,
                                      true, false, 192u * gib, &b), "budget 192G 4x1M");
    CHECK(b.engram_ssd_bytes == HY41_ENGRAM_TOTAL_Q8_0_BYTES, "Q8_0 engram bytes exact");
    CHECK(b.fits_target_ram, "INT4 + DFly + 4x 1M KV must fit 192 GiB");

    /* Hy4.1-flash FP8 packed + 1x 512K slot on 192 GiB Gorgon must fit, NOT on 128 GiB! */
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_FP8_PACKED, false, 524288u, 1u, 512u,
                                      true, false, 192u * gib, &b), "budget 192G FP8");
    CHECK(b.fits_target_ram, "FP8 packed + 512K must fit 192 GiB");
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_FP8_PACKED, false, 524288u, 1u, 512u,
                                      true, false, 128u * gib, &b), "budget 128G FP8");
    CHECK(!b.fits_target_ram, "FP8 packed must NOT fit 128 GiB");

    /* Hy4.1-flash symmetric INT8-g128 + BF16 static/dfly + 4x 128K slots fits 192 GiB Gorgon! */
    {
        const uint64_t sh[4] = { 512u, 3072u, 1536u, 0u };
        CHECK(hy41_dtype_nbytes(HY41_DTYPE_I8, 3u, sh) == 512ULL * 3072ULL * 1536ULL, "I8 nbytes");
        CHECK(strcmp(hy41_dtype_name(HY41_DTYPE_I8), "I8") == 0, "I8 name");
    }
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT8_G128, false, 131072u, 4u, 1024u,
                                      true, false, 192u * gib, &b), "budget 192G INT8-g128");
    CHECK(b.experts_bytes == HY41_INT8_ALL_EXPERTS_BYTES, "INT8-g128 experts bytes exact");
    CHECK(b.fits_target_ram, "INT8-g128 + BF16 static/dfly + 4x128K must fit 192 GiB");
    CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT8_G128, false, 131072u, 4u, 1024u,
                                      true, false, 128u * gib, &b), "budget 128G INT8-g128");
    CHECK(!b.fits_target_ram, "INT8-g128 must NOT fit 128 GiB");

    /* Exact chunk/context scratch estimator must reflect ~609 MiB total growth at 4x131k (chunk 512 -> 1024). */
    {
        hy41_memory_budget b512, b1024;
        CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT8_G128, false, 131072u, 4u, 512u,
                                          true, false, 192u * gib, &b512), "budget 4x131k c512");
        CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT8_G128, false, 131072u, 4u, 1024u,
                                          true, false, 192u * gib, &b1024), "budget 4x131k c1024");
        const uint64_t mib = 1024ULL * 1024ULL;
        /* Absolute requests from alloc_caches_and_scratch, including mapped storage.
         * The 512 -> 1024 delta alone cancels a constant overestimate. */
        CHECK(hy41_estimate_scratch_bytes(HY41_VARIANT_INT8_G128, 131072u, 512u, true) == UINT64_C(577802248),
              "INT8 scratch at aligned chunk");
        CHECK(hy41_estimate_scratch_bytes(HY41_VARIANT_INT4_NATIVE, 131072u, 513u, true) == UINT64_C(578912560),
              "INT4 scratch at unaligned chunk");
        hy41_memory_budget resident;
        CHECK(hy41_estimate_memory_budget(HY41_VARIANT_BF16_NATIVE, false, 131072u, 4u, 512u, true, false,
                                          0u, &resident), "BF16 resident budget");
        CHECK(resident.experts_bytes == HY41_BF16_ALL_EXPERTS_BYTES, "resident BF16 expert total");
        CHECK(resident.scratch_overhead_bytes == UINT64_C(779173896) - 16u * HY41_BF16_EXPERT_TOTAL_BYTES +
                                                 UINT64_C(536870912), "resident BF16 excludes streaming buffers");
        /* Absolute allocation requests for the reference INT8 bundle and four KV slots. */
        CHECK(b1024.static_bytes == UINT64_C(14015512576) && b1024.dfly_bytes == UINT64_C(1704231936),
              "BF16 static and DFly worker arenas");
        CHECK(b1024.kv_cache_bytes + b1024.indexpool_cache_bytes + b1024.swa_cache_bytes ==
              UINT64_C(7863313408), "per-slot carry, rewind and DFly state");
        CHECK(b1024.total_ram_bytes == UINT64_C(176166463496), "INT8 resident reference budget");
        hy41_memory_budget without_dfly;
        CHECK(hy41_estimate_memory_budget(HY41_VARIANT_INT8_G128, false, 131072u, 4u, 1024u,
                                          false, false, 0u, &without_dfly), "INT8 no DFly");
        CHECK(without_dfly.total_ram_bytes == UINT64_C(174452907304), "INT8 budget without DFly");
        const uint64_t delta_total = b1024.total_ram_bytes - b512.total_ram_bytes;
        CHECK(delta_total == UINT64_C(638939136),
              "4x131k chunk 512->1024 delta must be ~609 MiB");
        const uint64_t sc_1m_512  = hy41_estimate_scratch_bytes(HY41_VARIANT_INT8_G128, 1048576u, 512u, true);
        const uint64_t sc_1m_1024 = hy41_estimate_scratch_bytes(HY41_VARIANT_INT8_G128, 1048576u, 1024u, true);
        CHECK(sc_1m_1024 > sc_1m_512 + 540u * mib, "1M ctx chunk 512->1024 scratch delta > 540 MiB");
        CHECK(sc_1m_1024 == hy41_estimate_scratch_bytes(HY41_VARIANT_INT8_G128, 131072u, 1024u, true),
              "score workspace shared with latent output");
        CHECK(hy41_attn_workspace_floats(1u, 262144u) == 262144u, "one full score row at 1M");
        CHECK(hy41_estimate_scratch_bytes(HY41_VARIANT_INT8_G128, 0u, 512u, true) == 0u, "zero ctx rejected");
    }
    return 0;
}

int main(void)
{
    if (test_layer_topology() != 0) return 1;
    if (test_engram_hasher() != 0)  return 1;
    if (test_pack_container() != 0) return 1;
    if (test_memory_budgets() != 0) return 1;
    printf("test_hy41_architecture: OK (42 layers, 12 DSA / 30 SWA, 4 Engram = %" PRIu64 " rows, INT4 = %" PRIu64 " B)\n",
           HY41_ENGRAM_TOTAL_ROWS, HY41_INT4_ALL_EXPERTS_BYTES);
    return 0;
}

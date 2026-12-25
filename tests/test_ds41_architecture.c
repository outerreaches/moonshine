#include "ds41_architecture.h"
#include "ds41_worker.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_layer_topology(void)
{
    uint32_t kv_sources = 0u, comp_gates = 0u, idx_sources = 0u, engram_layers = 0u;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        uint32_t ratio = ds41_layer_compress_ratio(l);
        if (l < 2u) {
            assert(ratio == 0u);
            assert(ds41_layer_kv_source(l) == -1);
            assert(ds41_layer_topk_source(l) == -1);
        } else if (l < 20u) {
            assert(ratio == 2u);
            assert(ds41_layer_kv_source(l) == (l < 8u ? 2 : (l < 14u ? 8 : 14)));
            assert(ds41_layer_topk_source(l) == ds41_layer_kv_source(l));
        } else {
            assert(ratio == 1u);
            assert(ds41_layer_kv_source(l) == 20);
            assert(ds41_layer_topk_source(l) == (int32_t)(20u + ((l - 20u) / 4u) * 4u));
        }
        if (ds41_layer_is_kv_source(l)) {
            kv_sources++;
            assert(ds41_layer_kv_source_slot(l) >= 0);
        } else {
            assert(ds41_layer_kv_source_slot(l) == -1);
        }
        if (ds41_layer_has_comp_gate(l)) comp_gates++;
        if (ds41_layer_is_index_source(l)) idx_sources++;
        if (ds41_layer_engram_index(l) >= 0) engram_layers++;
    }
    assert(kv_sources == DS41_KV_SOURCE_COUNT);
    assert(comp_gates == 3u);
    assert(idx_sources == DS41_INDEX_SOURCE_COUNT);
    assert(engram_layers == DS41_ENGRAM_LAYER_COUNT);
    assert(ds41_layer_engram_index(1u) == 0);
    assert(ds41_layer_engram_index(14u) == 1);
}

static void test_mxfp4_repack_and_zero_gauge(void)
{
    uint8_t gguf_blk[17];
    gguf_blk[0] = 127u; /* E8M0 scale = 1.0 */
    for (uint32_t j = 0u; j < 16u; ++j) {
        uint8_t lo = (uint8_t)(j & 0x0fu);
        uint8_t hi = (uint8_t)((15u - j) & 0x0fu);
        gguf_blk[1u + j] = (uint8_t)(lo | (hi << 4u));
    }
    uint8_t packed[16], scale[1];
    uint64_t nz = 0u;
    ds41_deinterleave_mxfp4_matrix(gguf_blk, 1u, packed, scale, &nz);
    assert(scale[0] == 127u);
    assert(nz == 2u); /* one 0x8 in lo half (j=8) and one in hi half (j=7) */
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint8_t e0 = (uint8_t)(2u * k);
        uint8_t e1 = (uint8_t)(2u * k + 1u);
        if (e0 == 8u) e0 = 0u;
        if (e1 == 8u) e1 = 0u;
        assert((packed[k] & 0x0fu) == e0);
        assert((packed[k] >> 4u) == e1);

        uint8_t h0 = (uint8_t)(15u - 2u * k);
        uint8_t h1 = (uint8_t)(15u - (2u * k + 1u));
        if (h0 == 8u) h0 = 0u;
        if (h1 == 8u) h1 = 0u;
        assert((packed[8u + k] & 0x0fu) == h0);
        assert((packed[8u + k] >> 4u) == h1);
    }
}

static void test_byte_contract(void)
{
    assert(DS41_EXPERT_MAT_PACKED_BYTES + DS41_EXPERT_MAT_SCALE_BYTES == DS41_EXPERT_MAT_RAW_BYTES);
    assert(DS41_EXPERT_MAT_RAW_BYTES * 3u == DS41_EXPERT_TOTAL_BYTES);
    assert(DS41_EXPERT_DOWN_SCALE_OFF + DS41_EXPERT_MAT_SCALE_BYTES == DS41_EXPERT_TOTAL_BYTES);
    assert(DS41_EXPERT_TOTAL_BYTES % 4096u == 0u);
    assert(DS41_EXPERT_MAT_PACKED_BYTES % 16384u == 0u);
    assert(DS41_EXPERT_MAT_SCALE_BYTES % 8192u == 0u);
    assert(DS41_STATIC_TENSOR_BYTES + DS41_ROUTED_TENSOR_BYTES == DS41_TOTAL_TENSOR_BYTES);
}

static void test_prefix_and_yoco_policy(void)
{
    /* Verify YOCO strict >20% saving threshold (4 * reuse > 5 * restart). */
    assert(!ds41_should_yoco_restart(5000u, 300u, true));    /* 18.28% saving <= 20% -> keep reuse */
    assert(!ds41_should_yoco_restart(5000u, 300u, false));   /* YOCO off -> keep reuse */
    assert(ds41_should_yoco_restart(10772u, 780u, true));    /* 31.23% saving > 20% -> restart */
    assert(ds41_should_yoco_restart(11725u, 780u, true));    /* 32.6% saving > 20% -> restart */
    /* Exact 20.0% boundary: restart = 0.8 * reuse -> must NOT restart (strict > 20%). */
    /* 21*N + 19*2560 = 32*(N - K) => for N=4096: restart = 86016 + 48640 = 134656,
     * 134656 / 32 = 4208 > N; for N=8192: restart = 172032 + 48640 = 220672 = 32 * 6896 => K = 1296! */
    assert(!ds41_should_yoco_restart(8192u, 1296u, true));   /* exact 20.000% saving -> false */
    assert(ds41_should_yoco_restart(8192u, 1294u, true));    /* 20.023% saving > 20% -> true */

    /* Verify fresh-aligned prefix parity across chunk=512 and chunk=1024 for N=1..4200. */
    const uint32_t chunks[2] = { 512u, 1024u };
    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t C = chunks[ci];
        for (int yi = 0; yi < 2; ++yi) {
            const bool yoco = (yi != 0);
            for (size_t N = 1u; N <= 4200u; ++N) {
                const size_t skip = ds41_yoco_compute_skip_end(N, C, yoco);
                assert((skip & 1u) == 0u);
                if (skip > 0u) {
                    assert(N > DS41_YOCO_TAIL_CONE && skip <= N - DS41_YOCO_TAIL_CONE);
                    const size_t s_rem = skip % C;
                    const size_t t_rem = (N - skip) % C;
                    assert(s_rem == 0u || s_rem >= DS41_MIN_FULL_WMMA_CHUNK);
                    assert(t_rem == 0u || t_rem >= DS41_MIN_FULL_WMMA_CHUNK);
                }
                const uint32_t fresh_last_T = (uint32_t)((((N - skip) - 1u) % C) + 1u);
                /* Check exact repeat and partial lcp probes. */
                const size_t lcps[4] = { N, (N > 10u) ? (N - 10u) : 0u, (N > 133u) ? (N - 133u) : 0u, (N / 2u) };
                for (int li = 0; li < 4; ++li) {
                    const uint32_t k = ds41_align_prefix_keep(N, (uint32_t)lcps[li], C, yoco);
                    assert(k <= lcps[li] && (k & 1u) == 0u);
                    if (k > 0u) {
                        const uint32_t pf = (uint32_t)N - k;
                        const uint32_t last_T = ((pf - 1u) % C) + 1u;
                        if (fresh_last_T < DS41_MIN_FULL_WMMA_CHUNK) {
                            /* Short fresh tail MUST match fresh_last_T identically! */
                            assert(last_T == fresh_last_T);
                        } else {
                            /* Full-WMMA fresh tail MUST keep every reused chunk >= 18 rows! */
                            assert(pf >= DS41_MIN_FULL_WMMA_CHUNK);
                            assert(last_T >= DS41_MIN_FULL_WMMA_CHUNK);
                        }
                    }
                }
            }
        }
    }

    /* Spot-check key review boundary cases explicitly. */
    assert(ds41_align_prefix_keep(1025u, 1024u, 1024u, true) == 1024u); /* 1024 + 1 */
    assert(ds41_align_prefix_keep(1040u, 1024u, 1024u, true) == 1024u); /* 1024 + 16 */
    assert(ds41_align_prefix_keep(1041u, 1024u, 1024u, true) == 1024u); /* 1024 + 17 (n_emit=8) */
    assert(ds41_align_prefix_keep(1042u, 1042u, 1024u, true) == 1024u); /* 1024 + 18 (full WMMA) */
    assert(ds41_align_prefix_keep(1040u, 136u,  1024u, true) == 0u);    /* short-tail fallback to fresh */
    assert(ds41_align_prefix_keep(1040u, 600u,  512u,  true) == 512u);  /* 512 + 512 + 16 */
    assert(ds41_align_prefix_keep(2064u, 2048u, 1024u, true) == 2048u); /* 1024 + 1024 + 16 */
    assert(ds41_align_prefix_keep(476u,  460u,  512u,  true) == 458u);  /* Shell -> 18 rows */
    assert(ds41_align_prefix_keep(477u,  460u,  512u,  true) == 458u);  /* Find  -> 19 rows (n_emit=9) */
    assert(ds41_align_prefix_keep(482u,  460u,  512u,  true) == 460u);  /* Plan  -> 22 rows */

    /* YOCO shorter-prompt rewind exact light-cone guard:
     *   - Final logits (L39 output at N-1): 19 upper SWA layers (L21..39) -> N - 2414 >= yoco_valid_from
     *   - DSpark features (L39 input = L38 output at N-133): 18 upper SWA layers -> N - 2419 >= yoco_valid_from */
    const uint32_t yoco_10772 = (uint32_t)ds41_yoco_compute_skip_end(10772u, 1024u, true);
    assert(yoco_10772 == 8212u);
    assert(ds41_yoco_rewind_safe(0u, 10440u, 1024u, true, true));
    assert(ds41_yoco_rewind_safe(yoco_10772, 10772u, 1024u, true, true));
    assert(ds41_yoco_rewind_safe(yoco_10772, 12000u, 1024u, true, true));
    assert(!ds41_yoco_rewind_safe(yoco_10772, 10440u, 1024u, true, false));
    assert(!ds41_yoco_rewind_safe(yoco_10772, 10440u, 1024u, true, true));
    assert(ds41_yoco_rewind_safe(yoco_10772, 10678u, 1024u, true, false));
    assert(ds41_yoco_rewind_safe(yoco_10772, 10678u, 1024u, true, true));
    assert(ds41_yoco_rewind_safe(yoco_10772, 10677u, 1024u, true, true));
    /* Exact single-token boundaries at yoco_valid_from = 8212 */
    assert(ds41_yoco_rewind_safe(yoco_10772, 10631u, 1024u, true, true));
    assert(!ds41_yoco_rewind_safe(yoco_10772, 10630u, 1024u, true, true));
    assert(ds41_yoco_rewind_safe(yoco_10772, 10630u, 1024u, true, false));
    assert(ds41_yoco_rewind_safe(yoco_10772, 10626u, 1024u, true, false));
    assert(!ds41_yoco_rewind_safe(yoco_10772, 10625u, 1024u, true, false));
    assert(!ds41_yoco_rewind_safe(yoco_10772, 10625u, 1024u, true, true));
    assert(!ds41_yoco_rewind_safe(8212u, 2000u, 1024u, false, false));
    assert(!ds41_yoco_rewind_safe(8212u, 2414u, 1024u, false, false));
}

int main(int argc, char **argv)
{
    test_layer_topology();
    test_mxfp4_repack_and_zero_gauge();
    test_byte_contract();
    test_prefix_and_yoco_policy();

    if (argc >= 2) {
        char err[512];
        nc5f_gguf_model m;
        if (!nc5f_gguf_open_path(&m, argv[1], err, sizeof err)) {
            fprintf(stderr, "open %s failed: %s\n", argv[1], err);
            return 1;
        }
        ds41_architecture_report rep;
        if (!ds41_architecture_validate(&m, &rep, err, sizeof err)) {
            fprintf(stderr, "validate %s failed: %s\n", argv[1], err);
            nc5f_gguf_close(&m);
            return 1;
        }
        printf("DS41 GGUF validated: tensors=%zu static_only=%d manifest=%s\n",
               m.tensor_count, (int)m.static_only, m.manifest_sha256);
        if (m.shard_count >= 1u) {
            ds41_engram_meta em;
            if (!ds41_load_engram_meta_from_gguf(m.shards[0].path, &em, err, sizeof err)) {
                fprintf(stderr, "load engram meta failed: %s\n", err);
                nc5f_gguf_close(&m);
                return 1;
            }
            printf("DS41 Engram meta validated: pad=%u layers=[%u,%u] mult0=%llu prime0=%llu\n",
                   em.pad_id, em.layer_ids[0], em.layer_ids[1],
                   (unsigned long long)em.multipliers[0], (unsigned long long)em.primes[0]);
        }
        nc5f_gguf_close(&m);
    }

    printf("test_ds41_architecture (%s): unit tests OK (40 layers, 6-plane MXFP4 repack bit-exact)\n",
           DS41_VARIANT_NAME);
    return 0;
}

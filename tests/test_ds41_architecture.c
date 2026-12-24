#include "ds41_architecture.h"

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

int main(int argc, char **argv)
{
    test_layer_topology();
    test_mxfp4_repack_and_zero_gauge();
    test_byte_contract();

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

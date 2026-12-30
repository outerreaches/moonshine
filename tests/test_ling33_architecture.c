#include "ling33_architecture.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void test_topology_and_offsets(void)
{
    uint32_t kda_n = 0u, mla_n = 0u, dense_n = 0u, moe_n = 0u, clamp_n = 0u;
    for (uint32_t L = 0u; L < LING33_LAYER_COUNT; ++L) {
        assert(ling33_layer_is_kda(L) != ling33_layer_is_mla(L));
        assert(ling33_layer_is_dense(L) != ling33_layer_is_moe(L));
        if (ling33_layer_is_kda(L)) {
            assert(ling33_layer_kda_slot(L) == (int32_t)kda_n);
            assert(ling33_layer_mla_slot(L) == -1);
            ++kda_n;
        } else {
            assert(ling33_layer_mla_slot(L) == (int32_t)mla_n);
            assert(ling33_layer_kda_slot(L) == -1);
            assert((L % 8u) == 7u);
            ++mla_n;
        }
        if (ling33_layer_is_dense(L)) {
            assert(ling33_layer_moe_slot(L) == -1);
            ++dense_n;
        } else {
            assert(ling33_layer_moe_slot(L) == (int32_t)moe_n);
            ++moe_n;
        }
        if (ling33_layer_swiglu_limit(L) > 0.0f) {
            assert(L >= 64u && L < 72u);
            assert(ling33_layer_swiglu_limit(L) == 10.0f);
            ++clamp_n;
        }
    }
    assert(kda_n == 63u);
    assert(mla_n == 9u);
    assert(dense_n == 4u);
    assert(moe_n == 68u);
    assert(clamp_n == 8u);
    assert(!ling33_layer_is_kda(72u) && !ling33_layer_is_mla(72u));
    assert(ling33_dspark_target_layer(0u) == 55);
    assert(ling33_dspark_target_layer(1u) == 63);
    assert(ling33_dspark_target_layer(2u) == 71);
    assert(ling33_dspark_target_layer(3u) == -1);

    /* Alignment invariants for O_DIRECT streaming */
    assert((LING33_FP8_EXPERT_SLOT_BYTES % 4096u) == 0u);
    assert((LING33_FP8_EXPERT_GATE_W_OFF % 4096u) == 0u);
    assert((LING33_FP8_EXPERT_UP_W_OFF % 4096u) == 0u);
    assert((LING33_FP8_EXPERT_DOWN_W_OFF % 4096u) == 0u);
    assert((LING33_FP8_EXPERT_GATE_S_OFF % 4096u) == 0u);
    assert((LING33_FP8_EXPERT_UP_S_OFF % 256u) == 0u);
    assert((LING33_FP8_EXPERT_DOWN_S_OFF % 256u) == 0u);
    assert(LING33_FP8_EXPERT_USED_BYTES <= LING33_FP8_EXPERT_SLOT_BYTES);
    assert((LING33_MXFP4_EXPERT_SLOT_BYTES % 4096u) == 0u);
    assert((LING33_MXFP4_EXPERT_SLOT_BYTES % 16384u) == 0u); /* exact MZG2 16 KiB tiles */
    assert(ling33_expert_slot_bytes(LING33_EXPERT_FMT_FP8) == LING33_FP8_EXPERT_SLOT_BYTES);
    assert(ling33_expert_slot_bytes(LING33_EXPERT_FMT_MXFP4) == LING33_MXFP4_EXPERT_SLOT_BYTES);
}

static void test_dtype_and_memory_budget(void)
{
    const uint64_t sh_fp8[4] = { 1280u, 4096u, 0u, 0u };
    assert(ling33_dtype_nbytes(LING33_DTYPE_F8_E4M3, 2u, sh_fp8) == 5242880u);
    assert(ling33_dtype_nbytes(LING33_DTYPE_MXFP4, 2u, sh_fp8) == 2785280u);
    const uint64_t sh_bad[4] = { 1280u, 33u, 0u, 0u };
    assert(ling33_dtype_nbytes(LING33_DTYPE_MXFP4, 2u, sh_bad) == 0u);

    /* Sparky 128 GiB (~110 GiB GTT): 80 FP8 slots @ 128K + DSpark fits cleanly */
    ling33_memory_budget b;
    ling33_estimate_memory_budget(&b, 131072u, 1u, 80u, LING33_EXPERT_FMT_FP8,
                                  true, true, 0u, UINT64_C(110) << 30);
    assert(b.fits_target_gtt);
    assert(b.total_cached_experts == 80u * 68u);

    /* Gorgon 192 GiB (~174 GiB GTT): 144 FP8 slots @ 512K + DSpark fits cleanly */
    ling33_estimate_memory_budget(&b, 524288u, 1u, 144u, LING33_EXPERT_FMT_FP8,
                                  true, true, 0u, UINT64_C(174) << 30);
    assert(b.fits_target_gtt);

    /* Gorgon 192 GiB (~174 GiB GTT): 272 MXFP4 slots @ 512K + DSpark fits cleanly */
    ling33_estimate_memory_budget(&b, 524288u, 1u, 272u, LING33_EXPERT_FMT_MXFP4,
                                  true, true, 0u, UINT64_C(174) << 30);
    assert(b.fits_target_gtt);
}

static void test_pack_container_roundtrip_and_fail_closed(void)
{
    char tmpl[] = "/tmp/test_ling33_pack_XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);

    const uint64_t data_off = 4096u;
    const uint64_t payload_bytes = 4096u;
    const uint64_t total_bytes = data_off + payload_bytes;

    ling33_pack_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, LING33_PACK_MAGIC, 8u);
    hdr.version       = LING33_PACK_VERSION;
    hdr.role          = LING33_PACK_ROLE_STATIC;
    hdr.tensor_count  = 1u;
    hdr.flags         = LING33_PACK_FLAG_STATIC_FP8;
    hdr.data_offset   = data_off;
    hdr.total_bytes   = total_bytes;

    ling33_pack_tensor ent;
    memset(&ent, 0, sizeof(ent));
    strcpy(ent.name, "model.norm.weight");
    ent.dtype    = LING33_DTYPE_BF16;
    ent.ndim     = 1u;
    ent.shape[0] = 2048u;
    ent.offset   = data_off;
    ent.nbytes   = payload_bytes;

    uint8_t *buf = (uint8_t *)calloc(1u, total_bytes);
    assert(buf != NULL);
    memcpy(buf, &hdr, sizeof(hdr));
    memcpy(buf + sizeof(hdr), &ent, sizeof(ent));
    buf[data_off] = 0x5Au;
    assert(write(fd, buf, total_bytes) == (ssize_t)total_bytes);
    close(fd);

    char err[256];
    ling33_pack_file pf;
    assert(ling33_pack_open(&pf, tmpl, true, false, err, sizeof(err)));
    const ling33_pack_tensor *found = ling33_pack_find(&pf, "model.norm.weight");
    assert(found != NULL && found->nbytes == payload_bytes && found->offset == data_off);
    assert(((const uint8_t *)pf.map_base)[data_off] == 0x5Au);
    /* Static contract must reject a 1-tensor file fail-closed */
    assert(!ling33_validate_static_pack(&pf, err, sizeof(err)));
    ling33_pack_close(&pf);

    /* Corrupt magic -> fail closed */
    buf[0] = 'X';
    FILE *fp = fopen(tmpl, "wb");
    assert(fp != NULL);
    assert(fwrite(buf, 1u, total_bytes, fp) == total_bytes);
    fclose(fp);
    assert(!ling33_pack_open(&pf, tmpl, false, false, err, sizeof(err)));

    free(buf);
    unlink(tmpl);
}

int main(void)
{
    test_topology_and_offsets();
    test_dtype_and_memory_budget();
    test_pack_container_roundtrip_and_fail_closed();
    puts("test_ling33_architecture: OK (72 layers, 63 KDA + 9 MLA/CSA, 68 MoE, FP8/MXFP4 slots 4 KiB-aligned)");
    return 0;
}

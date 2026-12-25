#include "ds41_architecture.h"
#include "ds41_snapshot.h"
#include "ds41_worker.h"

#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

    /* Wider 2-pass YOCO tail planner (caps 1312, 1408, 1536 -> 0/126977 3-tail-chunk lengths!) */
    const uint32_t two_pass_caps[3] = { 1312u, 1408u, 1536u };
    for (size_t ci = 0u; ci < 3u; ++ci) {
        const uint32_t tc = two_pass_caps[ci];
        for (uint32_t n = 4096u; n <= 36000u; ++n) {
            const size_t sk = ds41_yoco_compute_skip_end_ex(n, 1024u, tc, true);
            assert(sk > 0u && (sk & 1u) == 0u);
            const size_t tail = n - sk;
            assert(tail >= DS41_YOCO_TAIL_CONE);
            assert((sk % 1024u) == 0u || (sk % 1024u) >= DS41_MIN_FULL_WMMA_CHUNK);
            assert((tail % tc) == 0u || (tail % tc) >= DS41_MIN_FULL_WMMA_CHUNK);
            assert((tail + tc - 1u) / tc <= 2u); /* strictly <= 2 tail passes! */
            assert(ds41_yoco_rewind_safe_ex((uint32_t)sk, n, 1024u, tc, true, true));
        }
    }

    /* Prefix-preserving YOCO append skip (start_pos > 0, even): 460->10772, 4096->12288, 8192->16384 */
    {
        const size_t s1 = ds41_yoco_compute_append_skip_len(460u, 10772u - 460u, 1024u, 1408u, true);
        assert(s1 == 7752u && (460u + s1) == 8212u);
        const size_t s2 = ds41_yoco_compute_append_skip_len(4096u, 12288u - 4096u, 1024u, 1408u, true);
        assert(s2 == 5632u && (4096u + s2) == 9728u);
        const size_t s3 = ds41_yoco_compute_append_skip_len(8192u, 16384u - 8192u, 1024u, 1408u, true);
        assert(s3 == 5632u && (8192u + s3) == 13824u);
        assert(ds41_yoco_compute_append_skip_len(8192u, 20u, 1024u, 1408u, true) == 0u);
        assert(ds41_yoco_compute_append_skip_len(8191u, 8000u, 1024u, 1408u, true) == 0u); /* odd start_pos rejected */
    }

    /* YOCO tail staircase early-stop causal light-cone proof across caps & tail lengths 2560..2595 */
    {
        const uint32_t scaps[6] = { 1024u, 1280u, 1312u, 1408u, 1536u, 1920u };
        assert(ds41_yoco_staircase_stop_layer(1024u, 2560u) == 29u);
        assert(ds41_yoco_staircase_stop_layer(2048u, 2560u) == 37u);
        assert(ds41_yoco_staircase_stop_layer(1280u, 2560u) == 31u);
        assert(ds41_yoco_staircase_stop_layer(1408u, 2560u) == 32u);
        assert(ds41_yoco_staircase_stop_layer(1536u, 2560u) == 33u);
        assert(ds41_yoco_staircase_stop_layer(2560u, 2560u) == DS41_LAYER_COUNT);
        for (size_t ci = 0u; ci < 6u; ++ci) {
            const uint32_t cap = scaps[ci];
            for (size_t tlen = 2560u; tlen <= 2595u; ++tlen) {
                /* Simulate exact raw publication & output completion across chunks */
                size_t pub[DS41_LAYER_COUNT], comp[DS41_LAYER_COUNT];
                for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) { pub[l] = 0u; comp[l] = 0u; }
                for (size_t off = 0u; off < tlen; off += cap) {
                    const size_t end = (off + cap < tlen) ? (off + cap) : tlen;
                    const uint32_t stop = ds41_yoco_staircase_stop_layer(end, tlen);
                    for (uint32_t l = 20u; l < DS41_LAYER_COUNT; ++l) {
                        if (l > stop)  pub[l] = end;
                        if (l >= stop) comp[l] = end;
                    }
                }
                size_t first_out[DS41_LAYER_COUNT];
                first_out[20] = comp[20];
                for (uint32_t l = 21u; l < DS41_LAYER_COUNT; ++l) {
                    const size_t fkey = (pub[l] > first_out[l - 1u]) ? pub[l] : first_out[l - 1u];
                    first_out[l] = (comp[l] > fkey + 127u) ? comp[l] : (fkey + 127u);
                }
                const size_t logit_req = first_out[39] + 1u;
                size_t dspark_req = logit_req;
                for (uint32_t l = 36u; l <= 38u; ++l) {
                    if (first_out[l] + DS41_DSPARK_INJECT_KEEP > dspark_req) {
                        dspark_req = first_out[l] + DS41_DSPARK_INJECT_KEEP;
                    }
                }
                assert(logit_req == 2414u && dspark_req == 2419u);
            }
        }
    }

    /* Split 1024/1408 preserves exact 1024/1024 short-tile regime across EVERY length 1..131072
     * (including 1025, 1041, 1042, 1409, 2049 where global 1408 changes final short-tile layout). */
    {
        for (size_t n = 1u; n <= 131072u; ++n) {
            const size_t sk_base = ds41_yoco_compute_skip_end_ex(n, 1024u, 1024u, true);
            const size_t sk_split = ds41_yoco_compute_skip_end_ex(n, 1024u, 1408u, true);
            const uint32_t cap_base = (sk_base > 0u) ? 1024u : 1024u;
            const uint32_t cap_split = (sk_split > 0u) ? 1408u : 1024u;
            const uint32_t last_base = (uint32_t)((((n - sk_base) - 1u) % cap_base) + 1u);
            const uint32_t last_split = (uint32_t)((((n - sk_split) - 1u) % cap_split) + 1u);
            if (n <= DS41_YOCO_TAIL_CONE) {
                /* Below YOCO skip threshold: split 1024/1408 MUST match 1024/1024 identically! */
                assert(sk_base == 0u && sk_split == 0u);
                assert(last_split == last_base);
            } else {
                /* Above YOCO skip threshold: neither base nor split may drop into < 18-row tail! */
                assert(last_base >= DS41_MIN_FULL_WMMA_CHUNK);
                assert(last_split >= DS41_MIN_FULL_WMMA_CHUNK);
            }
        }
        /* Explicit spot checks from 2026-12-25 review (1025, 1041, 1042, 1409, 2049): */
        const size_t spot[5] = { 1025u, 1041u, 1042u, 1409u, 2049u };
        for (size_t i = 0u; i < 5u; ++i) {
            const size_t n = spot[i];
            assert(ds41_yoco_compute_skip_end_ex(n, 1024u, 1408u, true) == 0u);
            assert(ds41_align_prefix_keep_ex(n, (uint32_t)(n - 1u), 1024u, 1408u, true) ==
                   ds41_align_prefix_keep_ex(n, (uint32_t)(n - 1u), 1024u, 1024u, true));
        }
    }
}

static void test_snapshot_disk_roundtrip_and_integrity(void)
{
    char err[256];
    char path[256];
    snprintf(path, sizeof(path), "/tmp/test_ds41_snap_%ld.m41s", (long)getpid());

    for (int mode = 0; mode < 2; ++mode) {
        const bool compact = (mode == 0);
        const uint32_t seq_pos = compact ? 1024u : 514u;
        const uint32_t raw_count = 192u;
        const uint32_t raw_from = seq_pos - raw_count;
        const uint32_t dh_from = compact ? (seq_pos - 140u) : 0u;
        const uint32_t dh_to = compact ? seq_pos : 0u;

        ds41_session_snapshot *s = ds41_session_snapshot_alloc(
            compact, seq_pos, raw_from, raw_count, dh_from, dh_to, err, sizeof(err));
        assert(s != NULL);
        s->wmma_prefix_valid_to = seq_pos;
        s->yoco_valid_from = compact ? 512u : 0u;
        for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
            s->raw_valid_from[l] = (l >= 21u && compact) ? 512u : raw_from;
        }
        for (uint32_t i = 0u; i < seq_pos; ++i) s->token_history[i] = 100u + (i * 13u);
        for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
            for (size_t b = 0u; b < s->comp_kv_bytes[k]; ++b) s->comp_kv[k][b] = (uint8_t)((b * 31u + k * 7u) & 0xFFu);
            for (size_t b = 0u; b < s->idx_k_bytes[k]; ++b) s->idx_k[k][b] = (uint8_t)((b * 17u + k * 19u + 3u) & 0xFFu);
        }
        for (size_t i = 0u; i < s->raw_kv_elems; ++i) s->raw_kv_layers[i] = (uint16_t)((i * 257u + mode) & 0xFFFFu);
        for (uint32_t c = 0u; c < 3u; ++c) {
            for (uint32_t d = 0u; d < DS41_ATTN_HEAD_DIM; ++d) {
                s->carry_kv[c][d] = (float)(c + 1u) * 0.25f + (float)d * 0.001f;
                s->carry_score[c][d] = -0.5f * (float)(c + 1u) + (float)d * 0.002f;
            }
        }
        for (size_t i = 0u; i < s->dspark_hist_elems; ++i) {
            s->dspark_hist[i] = (float)((int)(i % 97u) - 48) * 0.03125f;
        }

        assert(ds41_session_snapshot_save_file(s, path, err, sizeof(err)));

        ds41_session_snapshot *loaded = NULL;
        assert(ds41_session_snapshot_load_file(path, &loaded, err, sizeof(err)));
        assert(loaded != NULL);
        assert(loaded->compact_kv == s->compact_kv);
        assert(loaded->seq_pos == s->seq_pos);
        assert(loaded->wmma_prefix_valid_to == s->wmma_prefix_valid_to);
        assert(loaded->yoco_valid_from == s->yoco_valid_from);
        assert(loaded->raw_from == s->raw_from);
        assert(loaded->raw_count == s->raw_count);
        assert(memcmp(loaded->raw_valid_from, s->raw_valid_from, sizeof(s->raw_valid_from)) == 0);
        assert(loaded->dspark_hist_valid_from == s->dspark_hist_valid_from);
        assert(loaded->dspark_hist_valid_to == s->dspark_hist_valid_to);
        assert(ds41_session_snapshot_bytes(loaded) == ds41_session_snapshot_bytes(s));
        assert(memcmp(loaded->token_history, s->token_history, (size_t)seq_pos * sizeof(uint32_t)) == 0);
        for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
            assert(loaded->comp_kv_bytes[k] == s->comp_kv_bytes[k]);
            assert(loaded->idx_k_bytes[k] == s->idx_k_bytes[k]);
            if (s->comp_kv_bytes[k] > 0u) assert(memcmp(loaded->comp_kv[k], s->comp_kv[k], s->comp_kv_bytes[k]) == 0);
            if (s->idx_k_bytes[k] > 0u) assert(memcmp(loaded->idx_k[k], s->idx_k[k], s->idx_k_bytes[k]) == 0);
        }
        assert(memcmp(loaded->raw_kv_layers, s->raw_kv_layers, s->raw_kv_elems * sizeof(uint16_t)) == 0);
        assert(memcmp(loaded->carry_kv, s->carry_kv, sizeof(s->carry_kv)) == 0);
        assert(memcmp(loaded->carry_score, s->carry_score, sizeof(s->carry_score)) == 0);
        assert(loaded->dspark_hist_elems == s->dspark_hist_elems);
        if (s->dspark_hist_elems > 0u) {
            assert(memcmp(loaded->dspark_hist, s->dspark_hist, s->dspark_hist_elems * sizeof(float)) == 0);
        }

        /* Metadata helpers must match full snapshot helpers identically (0-I/O scoring contract). */
        ds41_snapshot_meta meta;
        ds41_session_snapshot_get_meta(loaded, &meta);
        assert(ds41_snapshot_meta_can_truncate(&meta, seq_pos) == ds41_session_snapshot_can_truncate(loaded, seq_pos));
        assert(ds41_snapshot_meta_can_truncate(&meta, seq_pos - 2u) == ds41_session_snapshot_can_truncate(loaded, seq_pos - 2u));
        assert(!ds41_snapshot_meta_can_truncate(&meta, seq_pos - 1u)); /* odd rejected */
        assert(!ds41_snapshot_meta_can_truncate(&meta, raw_from));      /* needs SWA rows before raw_from */
        if (compact) {
            assert(ds41_snapshot_meta_has_dspark_history(&meta, seq_pos - 133u, 133u));
            assert(!ds41_snapshot_meta_has_dspark_history(&meta, seq_pos - 141u, 141u));
        } else {
            assert(!ds41_snapshot_meta_has_dspark_history(&meta, 0u, 10u));
        }

        /* Single-bit payload corruption MUST be rejected by 128-bit xxHash64 integrity check. */
        if (mode == 0) {
            int fd = open(path, O_RDWR);
            assert(fd >= 0);
            uint8_t b = 0u;
            assert(pread(fd, &b, 1u, 400) == 1);
            b ^= 0x01u;
            assert(pwrite(fd, &b, 1u, 400) == 1);
            close(fd);

            ds41_session_snapshot *bad = NULL;
            assert(!ds41_session_snapshot_load_file(path, &bad, err, sizeof(err)));
            assert(bad == NULL);
            assert(strstr(err, "checksum") != NULL);

            /* Truncation MUST be rejected. */
            assert(truncate(path, 256) == 0);
            assert(!ds41_session_snapshot_load_file(path, &bad, err, sizeof(err)));
            assert(bad == NULL);

            /* Bad magic MUST be rejected. */
            fd = open(path, O_RDWR);
            assert(fd >= 0);
            assert(pwrite(fd, "BAD!", 4u, 0) == 4);
            close(fd);
            assert(!ds41_session_snapshot_load_file(path, &bad, err, sizeof(err)));
            assert(bad == NULL);
            assert(strstr(err, "magic") != NULL);
        }

        ds41_session_snapshot_destroy(loaded);
        ds41_session_snapshot_destroy(s);
    }
    (void)unlink(path);
}

int main(int argc, char **argv)
{
    test_layer_topology();
    test_mxfp4_repack_and_zero_gauge();
    test_byte_contract();
    test_prefix_and_yoco_policy();
    test_snapshot_disk_roundtrip_and_integrity();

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

#include "nc5f_worker.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static size_t parse_u32_csv(const char *s, uint32_t *out, size_t cap)
{
    size_t n = 0u;
    const char *p = s;
    while (*p && n < cap) {
        while (*p == 32 || *p == 44 || *p == 9 || *p == 10 || *p == 13) p++;
        if (!*p) break;
        char *end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = static_cast<uint32_t>(v);
        p = end;
    }
    return n;
}

static size_t load_csv_file(const char *path, uint32_t *out, size_t cap)
{
    FILE *f = fopen(path, "r");
    if (!f) return 0u;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = static_cast<char *>(malloc((size_t)sz + 1u));
    if (!buf) { fclose(f); return 0u; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = 0;
    size_t n = parse_u32_csv(buf, out, cap);
    free(buf);
    return n;
}

static bool run_batch_exact_test(nc5f_worker *w, const uint32_t *prompt, size_t n_prompt)
{
    if (n_prompt < 8u) return true;
    char err[512];
    float *logits_b1 = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *logits_b4 = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *logits_rb = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    if (!logits_b1 || !logits_b4 || !logits_rb) return false;

    const size_t prefix = (n_prompt > 8u) ? 4u : (n_prompt - 4u);
    printf("\n=== BATCH & ROLLBACK EXACTNESS GATE (prefix=%zu, verify B=4) ===\n", prefix);

    /* 1. Reference: B=1 for prefix + 4 tokens */
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    for (size_t i = 0u; i < prefix; ++i) {
        if (!nc5f_worker_step_token(w, prompt[i], false, nullptr, nullptr, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    }
    uint32_t ref_ids[4]{};
    float ref_logs[4]{};
    for (uint32_t j = 0u; j < 4u; ++j) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, prompt[prefix + j], true, (j == 3u) ? logits_b1 : nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return false;
        }
        ref_ids[j] = st.next_token_id;
        ref_logs[j] = st.next_token_logit;
    }

    /* 2. Batched B=4 with save_snapshots=true */
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    for (size_t i = 0u; i < prefix; ++i) {
        if (!nc5f_worker_step_token(w, prompt[i], false, nullptr, nullptr, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    }
    uint32_t b4_ids[4]{};
    float b4_logs[4]{};
    nc5f_step_stats bst{};
    if (!nc5f_worker_step_batch(w, prompt + prefix, 4u, true, true, b4_ids, b4_logs, logits_b4, &bst, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        return false;
    }

    float max_abs_b4 = 0.0f;
    for (uint32_t v = 0u; v < NC5F_VOCAB_SIZE; ++v) {
        float d = fabsf(logits_b4[v] - logits_b1[v]);
        if (d > max_abs_b4) max_abs_b4 = d;
    }
    bool ids_match = true;
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (b4_ids[j] != ref_ids[j]) ids_match = false;
    }
    printf("  B=4 vs B=1: ids_match=%s max_abs_logit_diff=%.6f (%.1f ms | uniq=%.1f/L)\n",
           ids_match ? "PASS" : "FAIL", max_abs_b4, bst.total_ms,
           (double)bst.unique_experts / (double)NC5F_MOE_LAYER_COUNT);
    for (uint32_t j = 0u; j < 4u; ++j) {
        printf("    tok[%u]: B1=%u (%.4f) vs B4=%u (%.4f)\n", j, ref_ids[j], ref_logs[j], b4_ids[j], b4_logs[j]);
    }

    /* 3. Rollback zero-leakage gate: [tok0, JUNK1, JUNK2, JUNK3] -> rollback(1) -> [tok1..3]
     *    MUST be bit-identical (MAX_ABS == 0.000000) to [tok0, tok1, tok2, tok3] -> rollback(1) -> [tok1..3]! */
    if (!nc5f_worker_rollback(w, 1u, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    uint32_t rb_ids[4]{ b4_ids[0], 0u, 0u, 0u };
    for (uint32_t j = 1u; j < 4u; ++j) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, prompt[prefix + j], true, (j == 3u) ? logits_rb : nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return false;
        }
        rb_ids[j] = st.next_token_id;
    }
    /* Now repeat with 3 totally different rejected junk tokens in positions 1..3! */
    float *logits_junk_rb = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    for (size_t i = 0u; i < prefix; ++i) {
        if (!nc5f_worker_step_token(w, prompt[i], false, nullptr, nullptr, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    }
    uint32_t junk_batch[4] = { prompt[prefix], 42u, 1337u, 99999u };
    if (!nc5f_worker_step_batch(w, junk_batch, 4u, false, true, nullptr, nullptr, nullptr, nullptr, err, sizeof err) ||
        !nc5f_worker_rollback(w, 1u, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        free(logits_junk_rb);
        return false;
    }
    for (uint32_t j = 1u; j < 4u; ++j) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, prompt[prefix + j], true, (j == 3u) ? logits_junk_rb : nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            free(logits_junk_rb);
            return false;
        }
    }
    float max_abs_leak = 0.0f;
    for (uint32_t v = 0u; v < NC5F_VOCAB_SIZE; ++v) {
        float d = fabsf(logits_rb[v] - logits_junk_rb[v]);
        if (d > max_abs_leak) max_abs_leak = d;
    }
    free(logits_junk_rb);
    bool rb_ok = (rb_ids[1] == ref_ids[1] && rb_ids[2] == ref_ids[2] && rb_ids[3] == ref_ids[3] && max_abs_leak == 0.0f);
    printf("  Rollback(keep=1) zero-leakage (real vs JUNK1..3): %s max_abs_leak=%.6f (ids=%u,%u,%u)\n",
           rb_ok ? "PASS" : "FAIL", max_abs_leak, rb_ids[1], rb_ids[2], rb_ids[3]);
    fflush(stdout);

    free(logits_b1);
    free(logits_b4);
    free(logits_rb);
    return ids_match && rb_ok;
}

static float max_abs_diff_f32(const float *a, const float *b, uint32_t n)
{
    float m = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return NAN;
        float d = fabsf(a[i] - b[i]);
        if (!isfinite(d)) return NAN;
        if (d > m) m = d;
    }
    return m;
}

static bool run_paged_kv_exact_test(nc5f_worker    *w,
                                    const uint32_t *prompt,
                                    size_t          n_prompt,
                                    uint32_t        tile_kv_pos,
                                    uint32_t        mtp_k)
{
    if (n_prompt < 128u) {
        fprintf(stderr, "--paged-kv-check requires prompt >= 128 tokens (got %zu)\n", n_prompt);
        return false;
    }
    char err[512];
    const uint32_t n_dec = 8u;
    const uint32_t chunk_sz = 64u;
    float *l_ref_pf = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *l_got_pf = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *l_ref_sp = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *l_got_sp = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    if (!l_ref_pf || !l_got_pf || !l_ref_sp || !l_got_sp) return false;

    auto decode_steps = [&](uint32_t first_tok, uint32_t *ids) -> bool {
        ids[0] = first_tok;
        uint32_t produced = 1u;
        while (produced < n_dec) {
            if (mtp_k > 0u && nc5f_worker_has_mtp(w) && (n_dec - produced) > 1u) {
                uint32_t k = mtp_k;
                if (k > n_dec - produced) k = n_dec - produced;
                nc5f_spec_stats ss{};
                if (!nc5f_worker_speculate_step(w, ids[produced - 1u], k, &ss, err, sizeof err)) return false;
                for (uint32_t e = 0u; e < ss.emitted_tokens && produced < n_dec; ++e) {
                    ids[produced++] = ss.emitted_ids[e];
                }
            } else {
                nc5f_step_stats st{};
                if (!nc5f_worker_step_token(w, ids[produced - 1u], true, nullptr, &st, err, sizeof err)) return false;
                ids[produced++] = st.next_token_id;
            }
        }
        return true;
    };

    printf("\n=== PAGED KV FRAGMENTATION, PREEMPTION & MULTI-SLOT ISOLATION GATE (n=%zu tile=%u K=%u) ===\n",
           n_prompt, tile_kv_pos, mtp_k);

    /* 1. Reference arm: ascending contiguous pages (exact same chunk_sz as fragmented arm!) */
    uint32_t ref_tok0 = 0u, ref_ids[16]{};
    float dummy_l = 0.0f;
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) {
        fprintf(stderr, "paged-kv ref reset failed: %s\n", err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }
    for (size_t rpos = 0u; rpos < n_prompt; ) {
        const uint32_t c = (n_prompt - rpos > chunk_sz) ? chunk_sz : static_cast<uint32_t>(n_prompt - rpos);
        const bool is_last = (rpos + c == n_prompt);
        if (!nc5f_worker_prefill_chunk_step(w, prompt + rpos, nullptr, c, is_last,
                                            is_last ? &ref_tok0 : nullptr,
                                            is_last ? &dummy_l : nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "paged-kv ref chunk failed: %s\n", err);
            free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
            return false;
        }
        rpos += c;
    }
    if (!nc5f_worker_copy_last_logits_f32(w, l_ref_pf, err, sizeof err) ||
        !decode_steps(ref_tok0, ref_ids)) {
        fprintf(stderr, "paged-kv ref decode failed: %s\n", err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }

    /* 2. Fragmented arm: shuffle KV free stack + pause Slot 0 mid-prefill + run rogue probe in Slot 1 + resume! */
    if (!nc5f_worker_shuffle_kv_pool(w, UINT64_C(0x55AA1234DEADBEEF), err, sizeof err)) {
        fprintf(stderr, "shuffle_kv_pool failed: %s\n", err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }
    nc5f_select_status st_sel = NC5F_SELECT_DEFER_SLOTS;
    uint32_t slot0 = 0u, reused0 = 0u;
    if (!nc5f_worker_acquire_slot_for_prompt(w, prompt, n_prompt, true, &st_sel, &slot0, &reused0, err, sizeof err) ||
        st_sel != NC5F_SELECT_OK || reused0 != 0u) {
        fprintf(stderr, "acquire slot0 failed (st=%d): %s\n", (int)st_sel, err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }

    /* Prefill first half in 64-tok chunks, then pause! */
    const size_t split_pos = ((n_prompt / 2u) / chunk_sz) * chunk_sz;
    size_t pos = 0u;
    while (pos < split_pos) {
        const uint32_t c = (split_pos - pos > chunk_sz) ? chunk_sz : static_cast<uint32_t>(split_pos - pos);
        if (!nc5f_worker_prefill_chunk_step(w, prompt + pos, nullptr, c, false, nullptr, nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "slot0 pre-pause chunk failed: %s\n", err);
            free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
            return false;
        }
        pos += c;
    }

    /* Preempt with a 20-token rogue probe in another slot! */
    uint32_t probe[20];
    for (uint32_t i = 0u; i < 20u; ++i) probe[i] = 100u + i * 7u;
    uint32_t slot1 = 0u, reused1 = 0u, ptok = 0u;
    if (!nc5f_worker_acquire_slot_for_prompt(w, probe, 20u, true, &st_sel, &slot1, &reused1, err, sizeof err) ||
        st_sel != NC5F_SELECT_OK || slot1 == slot0) {
        fprintf(stderr, "preempt probe acquire failed (st=%d s1=%u s0=%u): %s\n", (int)st_sel, slot1, slot0, err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }
    if (!nc5f_worker_prefill(w, probe, 20u, true, &ptok, &dummy_l, nullptr, err, sizeof err) ||
        !nc5f_worker_step_token(w, ptok, true, nullptr, nullptr, err, sizeof err) ||
        !nc5f_worker_release_slot(w, slot1, true, err, sizeof err)) {
        fprintf(stderr, "preempt probe exec failed: %s\n", err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }

    /* Resume Slot 0 and finish prefill + checkpoint + decode! */
    uint32_t got_tok0 = 0u, got_ids[16]{};
    if (!nc5f_worker_activate_slot(w, slot0, err, sizeof err)) {
        fprintf(stderr, "resume slot0 failed: %s\n", err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }
    while (pos < n_prompt) {
        const uint32_t c = (n_prompt - pos > chunk_sz) ? chunk_sz : static_cast<uint32_t>(n_prompt - pos);
        const bool is_last = (pos + c == n_prompt);
        if (!nc5f_worker_prefill_chunk_step(w, prompt + pos, nullptr, c, is_last,
                                            is_last ? &got_tok0 : nullptr,
                                            is_last ? &dummy_l : nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "slot0 post-resume chunk failed: %s\n", err);
            free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
            return false;
        }
        pos += c;
    }
    if (!nc5f_worker_copy_last_logits_f32(w, l_got_pf, err, sizeof err) ||
        !nc5f_worker_save_prefix_checkpoint(w, err, sizeof err) ||
        !decode_steps(got_tok0, got_ids) ||
        !nc5f_worker_release_slot(w, slot0, true, err, sizeof err)) {
        fprintf(stderr, "slot0 decode/release failed: %s\n", err);
        free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
        return false;
    }

    const float diff_pf = max_abs_diff_f32(l_ref_pf, l_got_pf, NC5F_VOCAB_SIZE);
    bool ids_ok = true;
    for (uint32_t i = 0u; i < n_dec; ++i) {
        if (got_ids[i] != ref_ids[i]) ids_ok = false;
    }
    printf("  Fragmented + preempted (%zu tok): max_abs=%.9g ids=%s\n",
           n_prompt, diff_pf, ids_ok ? "EXACT" : "MISMATCH");

    /* 3. Rogue-probe isolation check: run 2nd probe, then Turn 2 of Slot 0 MUST hit prefix reuse == n_prompt! */
    uint32_t probe2[24];
    for (uint32_t i = 0u; i < 24u; ++i) probe2[i] = 500u + i * 11u;
    uint32_t slot2 = 0u, reused2 = 0u;
    bool iso_ok = true;
    if (!nc5f_worker_acquire_slot_for_prompt(w, probe2, 24u, true, &st_sel, &slot2, &reused2, err, sizeof err) ||
        st_sel != NC5F_SELECT_OK || slot2 == slot0 ||
        !nc5f_worker_prefill(w, probe2, 24u, true, &ptok, &dummy_l, nullptr, err, sizeof err) ||
        !nc5f_worker_release_slot(w, slot2, true, err, sizeof err)) {
        fprintf(stderr, "probe2 isolation failed: %s\n", err);
        iso_ok = false;
    }
    if (iso_ok) {
        uint32_t *turn2 = static_cast<uint32_t *>(malloc((n_prompt + 16u) * sizeof(uint32_t)));
        memcpy(turn2, prompt, n_prompt * sizeof(uint32_t));
        for (uint32_t i = 0u; i < 16u; ++i) turn2[n_prompt + i] = prompt[i];
        uint32_t t2_slot = 0u, t2_reused = 0u;
        if (!nc5f_worker_acquire_slot_for_prompt(w, turn2, n_prompt + 16u, true,
                                                 &st_sel, &t2_slot, &t2_reused, err, sizeof err) ||
            st_sel != NC5F_SELECT_OK || t2_slot != slot0 || t2_reused != n_prompt) {
            fprintf(stderr, "Turn 2 isolation failed (st=%d slot=%u exp=%u reused=%u exp=%zu): %s\n",
                    (int)st_sel, t2_slot, slot0, t2_reused, n_prompt, err);
            iso_ok = false;
        } else {
            printf("  Rogue-probe isolation (Turn 2): PASS (slot=%u, reused=%u/%zu tokens after 2 probes!)\n",
                   t2_slot, t2_reused, n_prompt);
            (void)nc5f_worker_release_slot(w, t2_slot, false, err, sizeof err);
        }
        free(turn2);
    }

    /* 4. Optional sparse >2048 fragmented tiled KV check (--tile-kv-pos > 2048) */
    bool sparse_ok = true;
    if (tile_kv_pos > NC5F_DSA_INDEXER_TOP_K) {
        uint32_t sp_ref_tok = 0u, sp_got_tok = 0u;
        uint32_t sp_ref_ids[16]{}, sp_got_ids[16]{};
        const size_t suf = 64u;
        /* Contiguous reference */
        if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
            !nc5f_worker_prefill(w, prompt, n_prompt, true, &sp_ref_tok, &dummy_l, nullptr, err, sizeof err) ||
            !nc5f_worker_tile_kv_to_pos(w, tile_kv_pos, err, sizeof err) ||
            !nc5f_worker_prefill(w, prompt, suf, true, &sp_ref_tok, &dummy_l, nullptr, err, sizeof err) ||
            !nc5f_worker_copy_last_logits_f32(w, l_ref_sp, err, sizeof err) ||
            !decode_steps(sp_ref_tok, sp_ref_ids)) {
            fprintf(stderr, "sparse ref failed: %s\n", err);
            sparse_ok = false;
        }
        /* Shuffled fragmented sparse check */
        if (sparse_ok &&
            (!nc5f_worker_shuffle_kv_pool(w, UINT64_C(0x1337C0DE87654321), err, sizeof err) ||
             !nc5f_worker_prefill(w, prompt, n_prompt, true, &sp_got_tok, &dummy_l, nullptr, err, sizeof err) ||
             !nc5f_worker_tile_kv_to_pos(w, tile_kv_pos, err, sizeof err) ||
             !nc5f_worker_prefill(w, prompt, suf, true, &sp_got_tok, &dummy_l, nullptr, err, sizeof err) ||
             !nc5f_worker_copy_last_logits_f32(w, l_got_sp, err, sizeof err) ||
             !decode_steps(sp_got_tok, sp_got_ids))) {
            fprintf(stderr, "sparse shuffled failed: %s\n", err);
            sparse_ok = false;
        }
        if (sparse_ok) {
            const float diff_sp = max_abs_diff_f32(l_ref_sp, l_got_sp, NC5F_VOCAB_SIZE);
            bool sp_ids = true;
            for (uint32_t i = 0u; i < n_dec; ++i) {
                if (sp_got_ids[i] != sp_ref_ids[i]) sp_ids = false;
            }
            sparse_ok = isfinite(diff_sp) && diff_sp == 0.0f && sp_ids;
            printf("  Sparse fragmented @%u (+%zu prefill + %u dec): max_abs=%.9g ids=%s\n",
                   tile_kv_pos, suf, n_dec, diff_sp, sp_ids ? "EXACT" : "MISMATCH");
        }
    }

    nc5f_kv_stats kvs{};
    nc5f_worker_get_kv_stats(w, &kvs);
    printf("  KV stats: slots=%u(act=%u,park=%u) pages=%u/%u evictions=%llu VmSwap=%llu KiB\n",
           kvs.kv_slots_total, kvs.kv_slots_active, kvs.kv_slots_parked,
           kvs.kv_pages_used, kvs.kv_pages_total, (unsigned long long)kvs.slot_evictions,
           (unsigned long long)nc5f_worker_vm_swap_kib());
    fflush(stdout);

    free(l_ref_pf); free(l_got_pf); free(l_ref_sp); free(l_got_sp);
    return isfinite(diff_pf) && diff_pf == 0.0f && ids_ok && iso_ok && sparse_ok;
}

static bool run_batch_decode_check(nc5f_worker *w, const uint32_t *prompt, size_t n_prompt,
                                   uint32_t tile_kv_pos, uint32_t n_bench_steps, uint32_t mtp_k)
{
    if (n_prompt < 64u) {
        fprintf(stderr, "batch-decode-check requires prompt >= 64 tokens (got %zu)\n", n_prompt);
        return false;
    }
    if (nc5f_worker_max_batch(w) < 4u) {
        fprintf(stderr, "batch-decode-check requires --max-batch 4 (got %u)\n", nc5f_worker_max_batch(w));
        return false;
    }
    char err[512];
    const uint32_t max_ctx = nc5f_worker_max_context(w);
    const uint32_t n_check = 12u;
    const uint32_t n_mtp_tail = 8u;
    uint32_t sp_pos = tile_kv_pos;
    if (sp_pos == 0u) {
        sp_pos = (max_ctx >= 12288u) ? 4096u : ((max_ctx >= 6144u) ? 2304u : 0u);
    }
    const bool do_sparse = (sp_pos > NC5F_DSA_INDEXER_TOP_K) && (sp_pos * 2u + 1024u < max_ctx);

    printf("\n=== CONTINUOUS BATCHED DECODE BIT-EXACT + SCALING GATE (B=1,2,3,4 | sparse=%s@%u | mtp=%s) ===\n",
           do_sparse ? "ON" : "OFF", sp_pos, nc5f_worker_has_mtp(w) ? "ON" : "OFF");

    /* Construct 4 distinct prompts spanning all 3 DSA regimes (short<=128, med>128, sparse>2048 x2). */
    const uint32_t base_lens[4]   = { 80u, 288u, 64u, 80u };
    const uint32_t tile_targets[4]= { 0u,  0u,   do_sparse ? sp_pos : 0u, do_sparse ? (sp_pos + 320u) : 0u };
    const uint32_t suf_lens[4]    = { 0u,  0u,   do_sparse ? 32u : 0u,    do_sparse ? 48u : 0u };

    uint32_t pbuf[4][320];
    uint32_t sbuf[4][64];
    for (uint32_t s = 0u; s < 4u; ++s) {
        const size_t shift = (s * 19u) % n_prompt;
        for (uint32_t i = 0u; i < base_lens[s]; ++i) {
            uint32_t tok = prompt[(shift + i) % n_prompt];
            if (i == 1u) tok = (tok + s + 1u) % NC5F_VOCAB_SIZE; /* guarantee distinct prefix per slot */
            pbuf[s][i] = tok;
        }
        for (uint32_t i = 0u; i < suf_lens[s]; ++i) {
            sbuf[s][i] = prompt[(shift + 37u + i) % n_prompt];
        }
    }

    auto populate_active_slot = [&](uint32_t s, uint32_t *out_first) -> bool {
        float fl = 0.0f;
        if (!nc5f_worker_prefill(w, pbuf[s], base_lens[s], true, out_first, &fl, nullptr, err, sizeof err)) {
            return false;
        }
        if (tile_targets[s] > 0u) {
            if (!nc5f_worker_tile_kv_to_pos(w, tile_targets[s], err, sizeof err) ||
                !nc5f_worker_prefill(w, sbuf[s], suf_lens[s], true, out_first, &fl, nullptr, err, sizeof err)) {
                return false;
            }
        }
        return true;
    };

    /* 1. Serial B=1 reference for all 4 sessions (capturing full 262,144-vocab logits on EVERY step). */
    uint32_t ref_first[4]{};
    uint32_t ref_ids[4][16]{};
    uint32_t ref_mtp_tail[16]{};
    float *ref_logits[4]{};
    float *got_logits_all = static_cast<float *>(malloc(4u * NC5F_VOCAB_SIZE * sizeof(float)));
    for (uint32_t s = 0u; s < 4u; ++s) {
        ref_logits[s] = static_cast<float *>(malloc((size_t)n_check * NC5F_VOCAB_SIZE * sizeof(float)));
        if (!ref_logits[s] || !got_logits_all) {
            fprintf(stderr, "OOM allocating batch-decode-check logits\n");
            for (uint32_t k = 0u; k <= s; ++k) free(ref_logits[k]);
            free(got_logits_all);
            return false;
        }
    }

    bool ok = true;
    for (uint32_t s = 0u; s < 4u && ok; ++s) {
        if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
            !populate_active_slot(s, &ref_first[s])) {
            fprintf(stderr, "serial ref slot %u prefill failed: %s\n", s, err);
            ok = false;
            break;
        }
        uint32_t cur = ref_first[s];
        for (uint32_t step = 0u; step < n_check; ++step) {
            nc5f_step_stats st{};
            float *lopt = ref_logits[s] + (size_t)step * NC5F_VOCAB_SIZE;
            if (!nc5f_worker_step_token(w, cur, true, lopt, &st, err, sizeof err)) {
                fprintf(stderr, "serial ref slot %u step %u failed: %s\n", s, step, err);
                ok = false;
                break;
            }
            cur = st.next_token_id;
            ref_ids[s][step] = cur;
        }
        if (ok && s == 0u) {
            for (uint32_t step = 0u; step < n_mtp_tail; ++step) {
                nc5f_step_stats st{};
                if (!nc5f_worker_step_token(w, cur, true, nullptr, &st, err, sizeof err)) {
                    fprintf(stderr, "serial ref mtp tail step %u failed: %s\n", step, err);
                    ok = false;
                    break;
                }
                cur = st.next_token_id;
                ref_mtp_tail[step] = cur;
            }
        }
    }

    auto acquire_and_populate_set = [&](const uint32_t *sess_idx, uint32_t B, uint64_t seed,
                                        uint32_t *out_sids, uint32_t *out_cur) -> bool {
        if (!nc5f_worker_shuffle_kv_pool(w, seed, err, sizeof err)) return false;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s = sess_idx[b];
            nc5f_select_status sel = NC5F_SELECT_DEFER_SLOTS;
            uint32_t sid = 0u, reused = 0u;
            if (!nc5f_worker_acquire_slot_for_prompt(w, pbuf[s], base_lens[s], false,
                                                     &sel, &sid, &reused, err, sizeof err) ||
                sel != NC5F_SELECT_OK) {
                fprintf(stderr, "acquire slot failed b=%u (sel=%d): %s\n", b, (int)sel, err);
                return false;
            }
            if (!populate_active_slot(s, &out_cur[b])) {
                fprintf(stderr, "populate slot %u (sess %u) failed: %s\n", sid, s, err);
                return false;
            }
            out_sids[b] = sid;
        }
        return true;
    };

    /* 2. Verify B_req = 2 (mixed short dense <=128 + sparse >2048) across ALL steps! */
    bool b2_ok = ok;
    if (ok) {
        const uint32_t sess2[2] = { 0u, 2u };
        uint32_t sids2[2]{}, cur2[2]{};
        float worst = 0.0f;
        bool ids_exact = true;
        if (!acquire_and_populate_set(sess2, 2u, UINT64_C(0xB2B2123456789ABC), sids2, cur2)) {
            b2_ok = false;
        } else {
            for (uint32_t step = 0u; step < n_check; ++step) {
                uint32_t nids[2]{};
                float nlogs[2]{};
                if (!nc5f_worker_step_multislot(w, sids2, cur2, 2u, nids, nlogs, got_logits_all, nullptr, err, sizeof err)) {
                    fprintf(stderr, "B=2 multislot step %u failed: %s\n", step, err);
                    b2_ok = false;
                    break;
                }
                for (uint32_t b = 0u; b < 2u; ++b) {
                    const uint32_t s = sess2[b];
                    const float d = max_abs_diff_f32(ref_logits[s] + (size_t)step * NC5F_VOCAB_SIZE,
                                                     got_logits_all + (size_t)b * NC5F_VOCAB_SIZE,
                                                     NC5F_VOCAB_SIZE);
                    if (!isfinite(d) || d > worst) worst = d;
                    if (nids[b] != ref_ids[s][step]) ids_exact = false;
                    cur2[b] = nids[b];
                }
            }
        }
        if (b2_ok) {
            b2_ok = isfinite(worst) && worst == 0.0f && ids_exact;
            printf("  [B=2] Mixed short(%u)+sparse(%u) fragmented (all %u steps): max_abs=%.9g ids=%s\n",
                   nc5f_worker_slot_seq_pos(w, sids2[0]), nc5f_worker_slot_seq_pos(w, sids2[1]),
                   n_check, worst, ids_exact ? "EXACT" : "MISMATCH");
        }
    }

    /* 2b. Verify B_req = 3 (short <=128 + medium >128 + sparse >2048) across ALL steps! */
    bool b3_ok = ok;
    if (ok) {
        const uint32_t sess3[3] = { 0u, 1u, 2u };
        uint32_t sids3[3]{}, cur3[3]{};
        float worst = 0.0f;
        bool ids_exact = true;
        if (!acquire_and_populate_set(sess3, 3u, UINT64_C(0xB3B3DEADBEEF0003), sids3, cur3)) {
            b3_ok = false;
        } else {
            for (uint32_t step = 0u; step < n_check; ++step) {
                uint32_t nids[3]{};
                float nlogs[3]{};
                if (!nc5f_worker_step_multislot(w, sids3, cur3, 3u, nids, nlogs, got_logits_all, nullptr, err, sizeof err)) {
                    fprintf(stderr, "B=3 multislot step %u failed: %s\n", step, err);
                    b3_ok = false;
                    break;
                }
                for (uint32_t b = 0u; b < 3u; ++b) {
                    const uint32_t s = sess3[b];
                    const float d = max_abs_diff_f32(ref_logits[s] + (size_t)step * NC5F_VOCAB_SIZE,
                                                     got_logits_all + (size_t)b * NC5F_VOCAB_SIZE,
                                                     NC5F_VOCAB_SIZE);
                    if (!isfinite(d) || d > worst) worst = d;
                    if (nids[b] != ref_ids[s][step]) ids_exact = false;
                    cur3[b] = nids[b];
                }
            }
        }
        if (b3_ok) {
            b3_ok = isfinite(worst) && worst == 0.0f && ids_exact;
            printf("  [B=3] Mixed short(%u)+med(%u)+sparse(%u) fragmented (all %u steps): max_abs=%.9g ids=%s\n",
                   nc5f_worker_slot_seq_pos(w, sids3[0]), nc5f_worker_slot_seq_pos(w, sids3[1]),
                   nc5f_worker_slot_seq_pos(w, sids3[2]),
                   n_check, worst, ids_exact ? "EXACT" : "MISMATCH");
        }
    }

    /* 3. Verify B_req = 4 (all 4 mixed regimes simultaneously) across ALL steps + instant MTP K=2 drop-to-1! */
    bool b4_ok = ok;
    bool drop_mtp_ok = true;
    uint32_t sids4[4]{}, cur4[4]{};
    if (ok) {
        const uint32_t sess4[4] = { 0u, 1u, 2u, 3u };
        float worst = 0.0f;
        bool ids_exact = true;
        if (!acquire_and_populate_set(sess4, 4u, UINT64_C(0xB4B4CAFEBABE1337), sids4, cur4)) {
            b4_ok = false;
        } else {
            for (uint32_t step = 0u; step < n_check; ++step) {
                uint32_t nids[4]{};
                float nlogs[4]{};
                if (!nc5f_worker_step_multislot(w, sids4, cur4, 4u, nids, nlogs, got_logits_all, nullptr, err, sizeof err)) {
                    fprintf(stderr, "B=4 multislot step %u failed: %s\n", step, err);
                    b4_ok = false;
                    break;
                }
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const float d = max_abs_diff_f32(ref_logits[b] + (size_t)step * NC5F_VOCAB_SIZE,
                                                     got_logits_all + (size_t)b * NC5F_VOCAB_SIZE,
                                                     NC5F_VOCAB_SIZE);
                    if (!isfinite(d) || d > worst) worst = d;
                    if (nids[b] != ref_ids[b][step]) ids_exact = false;
                    cur4[b] = nids[b];
                }
            }
        }
        if (b4_ok) {
            b4_ok = isfinite(worst) && worst == 0.0f && ids_exact;
            printf("  [B=4] All-4 mixed (%u,%u,%u,%u) fragmented (all %u steps): max_abs=%.9g ids=%s\n",
                   nc5f_worker_slot_seq_pos(w, sids4[0]), nc5f_worker_slot_seq_pos(w, sids4[1]),
                   nc5f_worker_slot_seq_pos(w, sids4[2]), nc5f_worker_slot_seq_pos(w, sids4[3]),
                   n_check, worst, ids_exact ? "EXACT" : "MISMATCH");

            /* Instant drop B=4 -> B=1 with MTP K=2 re-engagement on Slot 0! */
            if (b4_ok && nc5f_worker_has_mtp(w)) {
                const uint32_t use_k = (mtp_k > 0u) ? mtp_k : 2u;
                for (uint32_t b = 1u; b < 4u; ++b) {
                    (void)nc5f_worker_release_slot(w, sids4[b], false, err, sizeof err);
                }
                if (!nc5f_worker_activate_slot(w, sids4[0], err, sizeof err)) {
                    fprintf(stderr, "activate slot 0 after B=4 drop failed: %s\n", err);
                    drop_mtp_ok = false;
                } else {
                    uint32_t tail_got[16]{};
                    uint32_t emitted = 0u, cur = cur4[0];
                    uint64_t drafted = 0u, accepted = 0u;
                    while (emitted < n_mtp_tail) {
                        nc5f_spec_stats sp{};
                        if (!nc5f_worker_speculate_step(w, cur, use_k, &sp, err, sizeof err)) {
                            fprintf(stderr, "MTP K=%u re-engage failed: %s\n", use_k, err);
                            drop_mtp_ok = false;
                            break;
                        }
                        drafted += sp.k_drafted;
                        accepted += sp.accepted_drafts;
                        for (uint32_t j = 0u; j < sp.emitted_tokens && emitted < n_mtp_tail; ++j) {
                            tail_got[emitted++] = sp.emitted_ids[j];
                        }
                        cur = sp.emitted_ids[sp.emitted_tokens - 1u];
                    }
                    bool tail_exact = drop_mtp_ok;
                    for (uint32_t i = 0u; i < n_mtp_tail && tail_exact; ++i) {
                        if (tail_got[i] != ref_mtp_tail[i]) tail_exact = false;
                    }
                    drop_mtp_ok = tail_exact;
                    printf("  [B=4->1 MTP K=%u] Instant re-engage (%u tok): ids=%s acc=%llu/%llu (%.1f%%)\n",
                           use_k, n_mtp_tail, tail_exact ? "EXACT" : "MISMATCH",
                           (unsigned long long)accepted, (unsigned long long)drafted,
                           drafted ? (100.0 * (double)accepted / (double)drafted) : 0.0);
                }
            }
        }
    }

    /* 4. Aggregate Throughput Scaling Sweep: B=1(K=0), B=1(K=2), B=2(K=0), B=4(K=0) on warm cache! */
    const uint32_t bench_steps = (n_bench_steps >= 16u) ? n_bench_steps : 32u;
    if (ok && b2_ok && b3_ok && b4_ok && drop_mtp_ok) {
        printf("\n=== CONTINUOUS BATCHING SCALING SWEEP (%u steady steps, warm cache) ===\n", bench_steps);
        double b1_k0_tps = 0.0;
        const uint32_t bs[3] = { 1u, 2u, 4u };
        for (uint32_t bi = 0u; bi < 3u; ++bi) {
            const uint32_t B = bs[bi];
            const uint32_t sidx[4] = { 0u, 1u, 2u, 3u };
            uint32_t sids[4]{}, cur[4]{};
            /* Use dense 128-token distinct prompts for apples-to-apples scaling across B=1,2,4 */
            if (!nc5f_worker_shuffle_kv_pool(w, UINT64_C(0x5CA1E000) + B, err, sizeof err)) { ok = false; break; }
            for (uint32_t b = 0u; b < B; ++b) {
                nc5f_select_status sel = NC5F_SELECT_DEFER_SLOTS;
                uint32_t sid = 0u, reused = 0u;
                float fl = 0.0f;
                const uint32_t plen = 128u;
                if (!nc5f_worker_acquire_slot_for_prompt(w, pbuf[sidx[b]], base_lens[sidx[b]] < plen ? base_lens[sidx[b]] : plen,
                                                         false, &sel, &sid, &reused, err, sizeof err) ||
                    sel != NC5F_SELECT_OK ||
                    !nc5f_worker_prefill(w, pbuf[sidx[b]], base_lens[sidx[b]] < plen ? base_lens[sidx[b]] : plen,
                                         true, &cur[b], &fl, nullptr, err, sizeof err)) {
                    fprintf(stderr, "scaling setup B=%u failed: %s\n", B, err);
                    ok = false;
                    break;
                }
                sids[b] = sid;
            }
            if (!ok) break;
            /* 4 warmup steps */
            for (uint32_t stp = 0u; stp < 4u; ++stp) {
                uint32_t nids[4]{};
                if (!nc5f_worker_step_multislot(w, sids, cur, B, nids, nullptr, nullptr, nullptr, err, sizeof err)) {
                    ok = false; break;
                }
                for (uint32_t b = 0u; b < B; ++b) cur[b] = nids[b];
            }
            if (!ok) break;
            double tot_ms = 0.0, io_ms = 0.0;
            uint64_t hits = 0u, misses = 0u, uniq = 0u;
            for (uint32_t stp = 0u; stp < bench_steps; ++stp) {
                uint32_t nids[4]{};
                nc5f_step_stats st{};
                if (!nc5f_worker_step_multislot(w, sids, cur, B, nids, nullptr, nullptr, &st, err, sizeof err)) {
                    ok = false; break;
                }
                for (uint32_t b = 0u; b < B; ++b) cur[b] = nids[b];
                tot_ms += st.total_ms;
                io_ms += st.io_wait_ms;
                hits += st.cache_hits;
                misses += st.cache_misses;
                uniq += st.unique_experts;
            }
            if (!ok) break;
            const double agg_tps = 1000.0 * (double)(bench_steps * B) / tot_ms;
            const double usr_tps = agg_tps / (double)B;
            if (B == 1u) b1_k0_tps = agg_tps;
            printf("  B=%u (K=0): agg=%6.2f t/s (%5.2f t/s/usr, %.2fx vs B=1 K=0) | %5.1f ms/step (io=%4.1f ms) | hit=%5.2f%% uniq=%4.1f/L | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
                   B, agg_tps, usr_tps, b1_k0_tps > 0.0 ? (agg_tps / b1_k0_tps) : 1.0,
                   tot_ms / (double)bench_steps, io_ms / (double)bench_steps,
                   100.0 * (double)hits / (double)(hits + misses + 1u),
                   (double)uniq / ((double)bench_steps * NC5F_MOE_LAYER_COUNT),
                   (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
                   (unsigned long long)nc5f_worker_vm_swap_kib());
            if (B == 1u && nc5f_worker_has_mtp(w)) {
                const uint32_t use_k = (mtp_k > 0u) ? mtp_k : 2u;
                double sm_ms = 0.0, sm_io = 0.0;
                uint64_t sm_em = 0u, sm_dr = 0u, sm_ac = 0u, sm_h = 0u, sm_m = 0u;
                uint32_t ssteps = 0u;
                uint32_t ctok = cur[0];
                while (sm_em < bench_steps) {
                    nc5f_spec_stats sp{};
                    if (!nc5f_worker_speculate_step(w, ctok, use_k, &sp, err, sizeof err)) { ok = false; break; }
                    sm_ms += sp.total_ms; sm_io += sp.verify_io_wait_ms;
                    sm_em += sp.emitted_tokens; sm_dr += sp.k_drafted; sm_ac += sp.accepted_drafts;
                    sm_h += sp.cache_hits; sm_m += sp.cache_misses;
                    ssteps++;
                    ctok = sp.emitted_ids[sp.emitted_tokens - 1u];
                }
                if (ok && sm_ms > 0.0) {
                    const double mtp_tps = 1000.0 * (double)sm_em / sm_ms;
                    printf("  B=1 (K=%u): agg=%6.2f t/s (%5.2f t/s/usr, %.2fx vs B=1 K=0) | %5.1f ms/step (io=%4.1f ms) | acc=%4.1f%% hit=%5.2f%%\n",
                           use_k, mtp_tps, mtp_tps, b1_k0_tps > 0.0 ? (mtp_tps / b1_k0_tps) : 1.0,
                           sm_ms / (double)ssteps, sm_io / (double)ssteps,
                           sm_dr ? (100.0 * (double)sm_ac / (double)sm_dr) : 0.0,
                           100.0 * (double)sm_h / (double)(sm_h + sm_m + 1u));
                }
            }
            fflush(stdout);
        }
    }

    for (uint32_t s = 0u; s < 4u; ++s) free(ref_logits[s]);
    free(got_logits_all);
    return ok && b2_ok && b3_ok && b4_ok && drop_mtp_ok;
}

static bool run_prefix_reuse_exact_test(nc5f_worker *w, const uint32_t *prompt, size_t n_prompt)
{
    if (n_prompt < 80u) return true;
    char err[512];
    const uint32_t n_check = 40u;
    float *l_ref = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *l_got = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    if (!l_ref || !l_got) return false;

    auto gen_tail = [&](uint32_t first_tok, uint32_t *ids) -> bool {
        ids[0] = first_tok;
        for (uint32_t i = 1u; i < n_check; ++i) {
            nc5f_step_stats st{};
            if (!nc5f_worker_step_token(w, ids[i - 1u], true, nullptr, &st, err, sizeof err)) return false;
            ids[i] = st.next_token_id;
        }
        return true;
    };

    printf("\n=== PREFIX REUSE BIT-EXACT DIAGNOSTIC GATE (n_prompt=%zu) ===\n", n_prompt);

    /* Case 1: Pure B=1 LIVE end-of-turn reuse (0-copy): 48 + 6 gen + 48 vs cold 102 */
    const size_t p1 = 48u, extra = 6u, tail = n_prompt - p1;
    uint32_t t1_tok = 0u, g0 = 0u;
    float fl = 0.0f;
    if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
        !nc5f_worker_prefill(w, prompt, p1, false, &t1_tok, &fl, nullptr, err, sizeof err)) return false;
    uint32_t t1_gen[16]{};
    uint32_t cur = t1_tok;
    for (size_t i = 0u; i < extra; ++i) {
        t1_gen[i] = cur;
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, cur, true, nullptr, &st, err, sizeof err)) return false;
        cur = st.next_token_id;
    }
    const size_t n_full = p1 + extra + tail;
    uint32_t *p_full = static_cast<uint32_t *>(malloc(n_full * sizeof(uint32_t)));
    memcpy(p_full, prompt, p1 * sizeof(uint32_t));
    memcpy(p_full + p1, t1_gen, extra * sizeof(uint32_t));
    memcpy(p_full + p1 + extra, prompt + p1, tail * sizeof(uint32_t));

    uint32_t reused = 0u, got_ids[64]{}, ref_ids[64]{};
    if (!nc5f_worker_prepare_prefix(w, p_full, n_full, &reused, err, sizeof err) ||
        reused != (uint32_t)(p1 + extra) ||
        !nc5f_worker_prefill(w, p_full + reused, n_full - reused, false, &g0, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_copy_last_logits_f32(w, l_got, err, sizeof err) ||
        !gen_tail(g0, got_ids)) return false;
    if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
        !nc5f_worker_prefill(w, p_full, n_full, false, &g0, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_copy_last_logits_f32(w, l_ref, err, sizeof err) ||
        !gen_tail(g0, ref_ids)) return false;
    const float d_live_b1 = max_abs_diff_f32(l_got, l_ref, NC5F_VOCAB_SIZE);
    uint32_t m_live_b1 = 0u;
    for (uint32_t i = 0u; i < n_check; ++i) if (got_ids[i] == ref_ids[i]) m_live_b1++;
    printf("  [1] B=1 LIVE REUSE (cached=%u/%zu):        max_abs=%.6f tokens=%u/%u\n",
           reused, n_full, d_live_b1, m_live_b1, n_check);

    /* Case 2: Pure B=1 GDP CHECKPOINT RESTORE (48 -> save -> 6 junk -> restore -> 48) vs cold B=1 96 */
    if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
        !nc5f_worker_prefill(w, prompt, p1, false, &t1_tok, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_save_prefix_checkpoint(w, err, sizeof err)) return false;
    cur = t1_tok;
    for (size_t i = 0u; i < extra; ++i) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, cur, true, nullptr, &st, err, sizeof err)) return false;
        cur = st.next_token_id;
    }
    if (!nc5f_worker_prepare_prefix(w, prompt, n_prompt, &reused, err, sizeof err) ||
        reused != (uint32_t)p1 ||
        !nc5f_worker_prefill(w, prompt + reused, n_prompt - reused, false, &g0, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_copy_last_logits_f32(w, l_got, err, sizeof err) ||
        !gen_tail(g0, got_ids)) return false;
    if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
        !nc5f_worker_prefill(w, prompt, n_prompt, false, &g0, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_copy_last_logits_f32(w, l_ref, err, sizeof err) ||
        !gen_tail(g0, ref_ids)) return false;
    const float d_ckpt_b1 = max_abs_diff_f32(l_got, l_ref, NC5F_VOCAB_SIZE);
    uint32_t m_ckpt_b1 = 0u;
    for (uint32_t i = 0u; i < n_check; ++i) if (got_ids[i] == ref_ids[i]) m_ckpt_b1++;
    printf("  [2] B=1 CKPT RESTORE (cached=%u/%zu):      max_abs=%.6f tokens=%u/%u\n",
           reused, n_prompt, d_ckpt_b1, m_ckpt_b1, n_check);

    /* Case 3: CHUNKED SAME BOUNDARY (64 -> save -> 6 junk -> restore -> 32) vs cold CHUNKED (64+32) */
    const size_t p64 = 64u;
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "C3 reset: %s\n", err); return false; }
    if (!nc5f_worker_prefill(w, prompt, p64, true, &t1_tok, &fl, nullptr, err, sizeof err)) { fprintf(stderr, "C3 pf64: %s\n", err); return false; }
    if (!nc5f_worker_save_prefix_checkpoint(w, err, sizeof err)) { fprintf(stderr, "C3 save: %s\n", err); return false; }
    for (size_t i = 0u; i < extra; ++i) {
        const uint32_t junk_tok = (prompt[p64 + i] == 1050u) ? 1051u : 1050u;
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, junk_tok, false, nullptr, &st, err, sizeof err)) { fprintf(stderr, "C3 step %zu: %s\n", i, err); return false; }
    }
    if (!nc5f_worker_prepare_prefix(w, prompt, n_prompt, &reused, err, sizeof err)) { fprintf(stderr, "C3 prep: %s\n", err); return false; }
    if (reused != (uint32_t)p64) { fprintf(stderr, "C3 reused=%u expected=%zu (seq_pos=%u)\n", reused, p64, nc5f_worker_seq_pos(w)); return false; }
    if (!nc5f_worker_prefill(w, prompt + reused, n_prompt - reused, true, &g0, &fl, nullptr, err, sizeof err)) { fprintf(stderr, "C3 pf32: %s\n", err); return false; }
    if (!nc5f_worker_copy_last_logits_f32(w, l_got, err, sizeof err)) { fprintf(stderr, "C3 logits: %s\n", err); return false; }
    if (!gen_tail(g0, got_ids)) { fprintf(stderr, "C3 tail: %s\n", err); return false; }
    if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
        !nc5f_worker_prefill(w, prompt, n_prompt, true, &g0, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_copy_last_logits_f32(w, l_ref, err, sizeof err) ||
        !gen_tail(g0, ref_ids)) return false;
    const float d_ckpt_c64 = max_abs_diff_f32(l_got, l_ref, NC5F_VOCAB_SIZE);
    uint32_t m_ckpt_c64 = 0u;
    for (uint32_t i = 0u; i < n_check; ++i) if (got_ids[i] == ref_ids[i]) m_ckpt_c64++;
    printf("  [3] CHUNK64 CKPT RESTORE (cached=%u/%zu):  max_abs=%.6f tokens=%u/%u\n",
           reused, n_prompt, d_ckpt_c64, m_ckpt_c64, n_check);

    /* Case 4: CHUNKED (64+32) vs PURE B=1 (96) with NO prefix reuse */
    if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
        !nc5f_worker_prefill(w, prompt, n_prompt, false, &g0, &fl, nullptr, err, sizeof err) ||
        !nc5f_worker_copy_last_logits_f32(w, l_got, err, sizeof err) ||
        !gen_tail(g0, got_ids)) return false;
    const float d_c64_vs_b1 = max_abs_diff_f32(l_got, l_ref, NC5F_VOCAB_SIZE);
    uint32_t m_c64_vs_b1 = 0u;
    for (uint32_t i = 0u; i < n_check; ++i) if (got_ids[i] == ref_ids[i]) m_c64_vs_b1++;
    printf("  [4] CHUNK(64+32) vs B=1 (no reuse):        max_abs=%.6f tokens=%u/%u\n",
           d_c64_vs_b1, m_c64_vs_b1, n_check);

    free(p_full);
    free(l_ref);
    free(l_got);
    return (d_live_b1 == 0.0f && d_ckpt_b1 == 0.0f && d_ckpt_c64 == 0.0f &&
            m_live_b1 == n_check && m_ckpt_b1 == n_check && m_ckpt_c64 == n_check);
}

static bool run_trial(nc5f_worker    *w,
                      const char     *label,
                      const uint32_t *prompt,
                      size_t          n_prompt,
                      uint32_t        n_gen,
                      const uint32_t *ref_ids,
                      size_t          n_ref,
                      bool            reset_cache,
                      bool            batch_prefill,
                      uint32_t        mtp_k,
                      const nc5f_sample_params *sample_opt = nullptr)
{
    const bool sampling = (sample_opt && sample_opt->temperature > 1e-6f);
    nc5f_sample_params sparams{};
    if (sample_opt) sparams = *sample_opt;
    char err[512];
    if (!nc5f_worker_reset_state(w, reset_cache, err, sizeof err)) {
        fprintf(stderr, "[%s] reset failed: %s\n", label, err);
        return false;
    }

    printf("\n=== TRIAL: %s (prompt=%zu tok, gen=%u tok, reset_cache=%d, batch_pf=%d, mtp_k=%u) ===\n",
           label, n_prompt, n_gen, (int)reset_cache, (int)batch_prefill, mtp_k);
    fflush(stdout);

    uint32_t cur_tok = 0u;
    float cur_logit = 0.0f;
    nc5f_step_stats pf_st{};
    if (!nc5f_worker_prefill(w, prompt, n_prompt, batch_prefill, &cur_tok, &cur_logit, &pf_st, err, sizeof err)) {
        fprintf(stderr, "[%s] prefill failed: %s\n", label, err);
        return false;
    }
    const double pf_s = pf_st.total_ms / 1000.0;
    const uint64_t pf_tot = (uint64_t)pf_st.cache_hits + pf_st.cache_misses;
    printf("  prefill: %zu tok in %.2fs (%.2f t/s) | hits=%u misses=%u (%.1f%%) io_wait=%.1fms | tok0=%u (logit=%.3f)\n",
           n_prompt, pf_s, (double)n_prompt / pf_s,
           pf_st.cache_hits, pf_st.cache_misses,
           pf_tot ? 100.0 * (double)pf_st.cache_hits / (double)pf_tot : 100.0,
           pf_st.io_wait_ms, cur_tok, cur_logit);
    fflush(stdout);

    if (sampling) {
        if (!nc5f_worker_sample_last_logits(w, &sparams, &cur_tok, err, sizeof err)) {
            fprintf(stderr, "[%s] first sample failed: %s\n", label, err);
            return false;
        }
    }
    uint32_t *gen = static_cast<uint32_t *>(calloc(n_gen + 8u, sizeof(uint32_t)));
    gen[0] = cur_tok;

    uint32_t generated = 1u;
    if (mtp_k == 0u) {
        double dec_ms = 0.0, dec_io_ms = 0.0, dec_rt_ms = 0.0;
        double steady_ms = 0.0, steady_io_ms = 0.0;
        uint64_t dec_hits = 0u, dec_misses = 0u, dec_mzg2 = 0u, dec_raw = 0u;
        uint64_t steady_hits = 0u, steady_misses = 0u;
        uint32_t steady_n = 0u;

        for (uint32_t g = 1u; g < n_gen; ++g) {
            nc5f_step_stats st{};
            if (!nc5f_worker_step_token(w, cur_tok, true, nullptr, &st, err, sizeof err)) {
                fprintf(stderr, "[%s] decode step %u failed: %s\n", label, g, err);
                free(gen);
                return false;
            }
            if (sampling) {
                if (!nc5f_worker_sample_last_logits(w, &sparams, &cur_tok, err, sizeof err)) {
                    fprintf(stderr, "[%s] sample step %u failed: %s\n", label, g, err);
                    free(gen);
                    return false;
                }
            } else {
                cur_tok = st.next_token_id;
            }
            gen[g] = cur_tok;
            generated++;
            dec_ms += st.total_ms;
            dec_io_ms += st.io_wait_ms;
            dec_rt_ms += st.router_sync_ms;
            dec_hits += st.cache_hits;
            dec_misses += st.cache_misses;
            dec_mzg2 += st.mzg2_misses;
            dec_raw += st.raw_misses;
            if (g >= 8u) {
                steady_ms += st.total_ms;
                steady_io_ms += st.io_wait_ms;
                steady_hits += st.cache_hits;
                steady_misses += st.cache_misses;
                steady_n++;
            }
            if (g <= 6u || g == n_gen - 1u || (g % 32u) == 0u) {
                printf("    step %3u: id=%6u logit=%6.2f | %6.1f ms (io=%5.1f rt=%4.1f) | miss=%u (mzg2=%u raw=%u)\n",
                       g, cur_tok, st.next_token_logit, st.total_ms, st.io_wait_ms, st.router_sync_ms,
                       st.cache_misses, st.mzg2_misses, st.raw_misses);
                fflush(stdout);
            }
        }
        const uint32_t dec_steps = (n_gen > 1u) ? (n_gen - 1u) : 1u;
        printf("  DECODE ALL (%u steps): %.2f t/s (%.1f ms/tok | io=%.1f ms | rt=%.1f ms) | hit=%.2f%% (%.2f miss/L; mzg2=%llu raw=%llu)\n",
               dec_steps, 1000.0 * (double)dec_steps / dec_ms,
               dec_ms / dec_steps, dec_io_ms / dec_steps, dec_rt_ms / dec_steps,
               100.0 * (double)dec_hits / (double)(dec_hits + dec_misses),
               (double)dec_misses / ((double)dec_steps * NC5F_MOE_LAYER_COUNT),
               (unsigned long long)dec_mzg2, (unsigned long long)dec_raw);
        if (steady_n > 0u) {
            printf("  DECODE STEADY (%u steps): %.2f t/s (%.1f ms/tok | io=%.1f ms) | hit=%.2f%% (%.2f miss/L) | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
                   steady_n, 1000.0 * (double)steady_n / steady_ms,
                   steady_ms / steady_n, steady_io_ms / steady_n,
                   100.0 * (double)steady_hits / (double)(steady_hits + steady_misses),
                   (double)steady_misses / ((double)steady_n * NC5F_MOE_LAYER_COUNT),
                   (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
                   (unsigned long long)nc5f_worker_vm_swap_kib());
        }
    } else {
        /* MTP speculative decoding loop (K = 1..3) */
        double tot_ms = 0.0, dft_ms = 0.0, ver_ms = 0.0, io_ms = 0.0, rb_ms = 0.0, cu_ms = 0.0;
        double steady_ms = 0.0, steady_io_ms = 0.0;
        uint64_t tot_steps = 0u, tot_drafted = 0u, tot_accepted = 0u, tot_emitted = 0u;
        uint64_t steady_emitted = 0u, steady_steps = 0u, steady_drafted = 0u, steady_accepted = 0u;
        uint64_t tot_hits = 0u, tot_misses = 0u, tot_mzg2 = 0u, tot_raw = 0u, tot_uniq = 0u;

        while (generated < n_gen) {
            nc5f_spec_stats sp{};
            const bool sp_ok = sampling
                ? nc5f_worker_speculate_sample_step(w, cur_tok, mtp_k, &sparams, &sp, err, sizeof err)
                : nc5f_worker_speculate_step(w, cur_tok, mtp_k, &sp, err, sizeof err);
            if (!sp_ok) {
                fprintf(stderr, "[%s] speculate step %llu failed: %s\n", label, (unsigned long long)tot_steps, err);
                free(gen);
                return false;
            }
            tot_steps++;
            tot_ms += sp.total_ms;
            dft_ms += sp.draft_ms;
            ver_ms += sp.verify_ms;
            io_ms += sp.verify_io_wait_ms;
            rb_ms += sp.rollback_ms;
            cu_ms += sp.mtp_catchup_ms;
            tot_drafted += sp.k_drafted;
            tot_accepted += sp.accepted_drafts;
            tot_emitted += sp.emitted_tokens;
            tot_hits += sp.cache_hits;
            tot_misses += sp.cache_misses;
            tot_mzg2 += sp.mzg2_misses;
            tot_raw += sp.raw_misses;
            tot_uniq += sp.unique_experts;

            for (uint32_t j = 0u; j < sp.emitted_tokens; ++j) {
                if (generated < n_gen + 8u) gen[generated] = sp.emitted_ids[j];
                generated++;
            }
            cur_tok = sp.emitted_ids[sp.emitted_tokens - 1u];

            if (tot_steps > 3u) {
                steady_steps++;
                steady_ms += sp.total_ms;
                steady_io_ms += sp.verify_io_wait_ms;
                steady_drafted += sp.k_drafted;
                steady_accepted += sp.accepted_drafts;
                steady_emitted += sp.emitted_tokens;
            }
            if (tot_steps <= 5u || generated >= n_gen || (tot_steps % 15u) == 0u) {
                printf("    spec %3llu (tok=%3u): acc=%u/%u (+%u) | %6.1f ms (dft=%4.1f ver=%5.1f io=%5.1f cu=%3.1f) | miss=%u uniq=%.1f/L\n",
                       (unsigned long long)tot_steps, generated, sp.accepted_drafts, sp.k_drafted, sp.emitted_tokens,
                       sp.total_ms, sp.draft_ms, sp.verify_ms, sp.verify_io_wait_ms, sp.mtp_catchup_ms,
                       sp.cache_misses, (double)sp.unique_experts / (double)NC5F_MOE_LAYER_COUNT);
                fflush(stdout);
            }
        }
        printf("  MTP(K=%u) ALL (%llu steps, %llu tok): %.2f t/s (%.1f ms/tok | %.1f ms/step: dft=%.1f ver=%.1f io=%.1f rb=%.2f cu=%.2f)\n",
               mtp_k, (unsigned long long)tot_steps, (unsigned long long)tot_emitted,
               1000.0 * (double)tot_emitted / tot_ms, tot_ms / (double)tot_emitted,
               tot_ms / (double)tot_steps, dft_ms / (double)tot_steps, ver_ms / (double)tot_steps,
               io_ms / (double)tot_steps, rb_ms / (double)tot_steps, cu_ms / (double)tot_steps);
        printf("  MTP(K=%u) ACCEPT: %llu/%llu (%.1f%%) mean=%.2f tok/step | hit=%.2f%% (mzg2=%llu raw=%llu) uniq=%.1f/L\n",
               mtp_k, (unsigned long long)tot_accepted, (unsigned long long)tot_drafted,
               100.0 * (double)tot_accepted / (double)tot_drafted,
               (double)tot_emitted / (double)tot_steps,
               100.0 * (double)tot_hits / (double)(tot_hits + tot_misses),
               (unsigned long long)tot_mzg2, (unsigned long long)tot_raw,
               (double)tot_uniq / ((double)tot_steps * NC5F_MOE_LAYER_COUNT));
        if (steady_steps > 0u) {
            printf("  MTP(K=%u) STEADY (%llu steps, %llu tok): %.2f t/s (%.1f ms/tok | io=%.1f ms/step) | acc=%.1f%% mean=%.2f tok/step | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
                   mtp_k, (unsigned long long)steady_steps, (unsigned long long)steady_emitted,
                   1000.0 * (double)steady_emitted / steady_ms, steady_ms / (double)steady_emitted,
                   steady_io_ms / (double)steady_steps,
                   100.0 * (double)steady_accepted / (double)steady_drafted,
                   (double)steady_emitted / (double)steady_steps,
                   (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
                   (unsigned long long)nc5f_worker_vm_swap_kib());
        }
    }

    bool parity_ok = true;
    if (n_ref > 0u) {
        size_t cmp = (n_gen < n_ref) ? n_gen : n_ref;
        size_t matches = 0u;
        int first_diff = -1;
        for (size_t i = 0u; i < cmp; ++i) {
            if (gen[i] == ref_ids[i]) matches++;
            else if (first_diff < 0) first_diff = (int)i;
        }
        printf("  PARITY vs REF: %zu/%zu exact (first_diff=%d)\n", matches, cmp, first_diff);
        if (matches != cmp) {
            parity_ok = false;
            printf("    got:");
            for (size_t i = 0u; i < cmp && i < 16u; ++i) printf(" %u", gen[i]);
            printf("\n    ref:");
            for (size_t i = 0u; i < cmp && i < 16u; ++i) printf(" %u", ref_ids[i]);
            printf("\n");
        }
    }
    fflush(stdout);
    free(gen);
    return parity_ok;
}

int main(int argc, char **argv)
{
    nc5f_worker_config cfg{};
    cfg.max_context = 8192u;
    cfg.slots_per_layer = NC5F_DEFAULT_SLOTS;
    cfg.cache_policy = ERGO_CACHE_POLICY_GLOBAL_DLFU;
    cfg.dlfu_half_life = 32.0;
    cfg.static_q8 = false;
    cfg.shortcut_prefetch = true;
    cfg.force_raw_gguf = false;
    cfg.drive0_pct = 50u;

    const char *prompt_csv = nullptr, *prompt_file = nullptr;
    const char *ref_csv = nullptr, *ref_file = nullptr;
    const char *warm_file = nullptr, *warm_ref_file = nullptr;
    uint32_t n_gen = 40u, warm_gen = 64u, mtp_k = 0u;
    nc5f_sample_params sparams{ 0.0f, 1.0f, 0u, UINT64_C(42) };
    bool test_prefix_reuse = false;
    bool test_paged_kv = false;
    bool test_batch_decode = false;
    bool ab_shortcut = false, batch_prefill = false, mtp_sweep = false, test_batch_exact = false;
    uint32_t tile_kv_pos = 0u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) cfg.mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) cfg.mtp_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--mtp-k") == 0 && i + 1 < argc) mtp_k = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--mtp-sweep") == 0) mtp_sweep = true;
        else if (strcmp(argv[i], "--batch-prefill") == 0) batch_prefill = true;
        else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) cfg.prefill_chunk_size = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--tile-kv-pos") == 0 && i + 1 < argc) tile_kv_pos = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--test-batch-exact") == 0) { test_batch_exact = true; cfg.enable_rollback = true; }
        else if (strcmp(argv[i], "--mirror") == 0) cfg.mzg2_dir2_is_mirror = true;
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) cfg.slots_per_layer = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--half-life") == 0 && i + 1 < argc) cfg.dlfu_half_life = strtod(argv[++i], nullptr);
        else if (strcmp(argv[i], "--per-layer-dlfu") == 0) cfg.cache_policy = ERGO_CACHE_POLICY_PER_LAYER_DLFU;
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.max_context = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--static-q8") == 0) cfg.static_q8 = true;
        else if (strcmp(argv[i], "--disk-embed") == 0) cfg.disk_embed = true;
        else if (strcmp(argv[i], "--mtp-draft-q4") == 0) cfg.mtp_draft_q4 = true;
        else if (strcmp(argv[i], "--no-shortcut") == 0) cfg.shortcut_prefetch = false;
        else if (strcmp(argv[i], "--force-raw") == 0) cfg.force_raw_gguf = true;
        else if (strcmp(argv[i], "--ab-shortcut") == 0) ab_shortcut = true;
        else if (strcmp(argv[i], "--test-prefix-reuse") == 0) test_prefix_reuse = true;
        else if (strcmp(argv[i], "--paged-kv-check") == 0) { test_paged_kv = true; if (cfg.kv_slots < 4u) cfg.kv_slots = 4u; cfg.gdp_host_park = true; }
        else if (strcmp(argv[i], "--batch-decode-check") == 0) { test_batch_decode = true; if (cfg.kv_slots < 4u) cfg.kv_slots = 4u; if (cfg.max_batch < 4u) cfg.max_batch = 4u; cfg.gdp_host_park = true; }
        else if (strcmp(argv[i], "--kv-slots") == 0 && i + 1 < argc) cfg.kv_slots = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) cfg.max_batch = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--gdp-host-park") == 0) cfg.gdp_host_park = true;
        else if (strcmp(argv[i], "--no-gdp-host-park") == 0) cfg.gdp_host_park = false;
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) sparams.temperature = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) sparams.top_p = strtof(argv[++i], nullptr);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) sparams.top_k = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) sparams.rng_state = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) n_gen = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--warm-gen") == 0 && i + 1 < argc) warm_gen = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_csv = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--ref-ids") == 0 && i + 1 < argc) ref_csv = argv[++i];
        else if (strcmp(argv[i], "--ref-file") == 0 && i + 1 < argc) ref_file = argv[++i];
        else if (strcmp(argv[i], "--warm-prompt-file") == 0 && i + 1 < argc) warm_file = argv[++i];
        else if (strcmp(argv[i], "--warm-ref-file") == 0 && i + 1 < argc) warm_ref_file = argv[++i];
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!cfg.model_dir || (!prompt_csv && !prompt_file)) {
        fprintf(stderr, "missing --model-dir or --prompt-ids/--prompt-file\n");
        return 2;
    }

    const size_t prompt_cap = (cfg.max_context > 32768u) ? static_cast<size_t>(cfg.max_context) : 32768u;
    uint32_t *prompt = static_cast<uint32_t *>(malloc(prompt_cap * sizeof(uint32_t)));
    uint32_t *warm_p = static_cast<uint32_t *>(malloc(prompt_cap * sizeof(uint32_t)));
    uint32_t ref_ids[1024], warm_ref[1024];
    size_t n_prompt = prompt_file ? load_csv_file(prompt_file, prompt, prompt_cap)
                                  : parse_u32_csv(prompt_csv, prompt, prompt_cap);
    size_t n_ref = ref_file ? load_csv_file(ref_file, ref_ids, 1024u)
                            : (ref_csv ? parse_u32_csv(ref_csv, ref_ids, 1024u) : 0u);
    size_t n_warm = warm_file ? load_csv_file(warm_file, warm_p, prompt_cap) : 0u;
    size_t n_wref = warm_ref_file ? load_csv_file(warm_ref_file, warm_ref, 1024u) : 0u;

    char err[512];
    nc5f_worker *w = nullptr;
    if (!nc5f_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "nc5f_worker_create failed: %s\n", err);
        return 1;
    }

    bool ok = true;
    if (test_batch_exact) {
        ok = run_batch_exact_test(w, n_warm > 0u ? warm_p : prompt, n_warm > 0u ? n_warm : n_prompt);
    }
    if (ok && test_prefix_reuse) {
        ok = run_prefix_reuse_exact_test(w, prompt, n_prompt);
        nc5f_worker_destroy(w);
        free(prompt);
        free(warm_p);
        return ok ? 0 : 1;
    }
    if (ok && test_paged_kv) {
        ok = run_paged_kv_exact_test(w, prompt, n_prompt, tile_kv_pos, mtp_k);
        nc5f_worker_destroy(w);
        free(prompt);
        free(warm_p);
        return ok ? 0 : 1;
    }
    if (ok && test_batch_decode) {
        ok = run_batch_decode_check(w, prompt, n_prompt, tile_kv_pos, n_gen, mtp_k);
        nc5f_worker_destroy(w);
        free(prompt);
        free(warm_p);
        return ok ? 0 : 1;
    }
    const nc5f_sample_params *sp_arg = (sparams.temperature > 1e-6f) ? &sparams : nullptr;

    if (ok && mtp_sweep && nc5f_worker_has_mtp(w)) {
        bool all_par = true;
        if (n_warm > 0u) {
            all_par &= run_trial(w, "WARMUP_CODE_SHORT_K2", warm_p, n_warm, warm_gen, warm_ref, n_wref, true, true, 2u);
        }
        /* True unseen prose at K=2 right after code_short warmup! */
        all_par &= run_trial(w, "PROSE_UNSEEN_K2", prompt, n_prompt, n_gen, ref_ids, n_ref, false, true, 2u);
        /* Warm scaling curve K = 0, 1, 2, 3 on prose */
        const uint32_t ks[4] = { 0u, 1u, 2u, 3u };
        for (int ki = 0; ki < 4; ++ki) {
            char lbl[64];
            snprintf(lbl, sizeof lbl, "PROSE_WARM_K%u", ks[ki]);
            all_par &= run_trial(w, lbl, prompt, n_prompt, n_gen, sp_arg ? nullptr : ref_ids, sp_arg ? 0u : n_ref, false, true, ks[ki], sp_arg);
        }
        /* Code warm ceiling at K=3 */
        if (n_warm > 0u) {
            all_par &= run_trial(w, "CODE_SHORT_WARM_K3", warm_p, n_warm, warm_gen, warm_ref, n_wref, false, true, 3u);
        }
        ok = all_par;
    } else if (ok && n_warm > 0u) {
        nc5f_worker_set_shortcut_prefetch(w, true);
        ok = run_trial(w, "WARMUP_PROMPT", warm_p, n_warm, warm_gen, warm_ref, n_wref, true, batch_prefill, mtp_k);
        if (ok && ab_shortcut) {
            nc5f_worker_set_shortcut_prefetch(w, true);
            ok = run_trial(w, "UNSEEN_SHORTCUT_ON", prompt, n_prompt, n_gen, ref_ids, n_ref, false, batch_prefill, mtp_k);
        } else if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, cfg.shortcut_prefetch);
            ok = run_trial(w, cfg.shortcut_prefetch ? "UNSEEN_SHORTCUT_ON" : "UNSEEN_SHORTCUT_OFF",
                           prompt, n_prompt, n_gen, sp_arg ? nullptr : ref_ids, sp_arg ? 0u : n_ref, false, batch_prefill, mtp_k, sp_arg);
        }
    } else if (ok && ab_shortcut) {
        nc5f_worker_set_shortcut_prefetch(w, true);
        ok = run_trial(w, "SHORTCUT_ON_COLD", prompt, n_prompt, n_gen, ref_ids, n_ref, true, batch_prefill, mtp_k);
        if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, false);
            ok = run_trial(w, "SHORTCUT_OFF_COLD", prompt, n_prompt, n_gen, ref_ids, n_ref, true, batch_prefill, mtp_k);
        }
        if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, true);
            ok = run_trial(w, "SHORTCUT_ON_WARM", prompt, n_prompt, n_gen, ref_ids, n_ref, false, batch_prefill, mtp_k);
        }
    } else if (ok && tile_kv_pos > 0u) {
        /* 1. Prefill seed prompt [0..n_prompt) to populate real model KV/idx tensors & warm expert cache. */
        uint32_t first_tok = 0u;
        float first_logit = 0.0f;
        nc5f_step_stats seed_st{};
        printf("\n=== LONG-CTX PROBE: seed=%zu tok -> tile_kv_pos=%u, probe_pf=512 tok, gen=%u tok (chunk=%u, mtp_k=%u) ===\n",
               n_prompt, tile_kv_pos, n_gen, cfg.prefill_chunk_size ? cfg.prefill_chunk_size : 64u, mtp_k);
        if (!nc5f_worker_reset_state(w, false, err, sizeof err) ||
            !nc5f_worker_prefill(w, prompt, n_prompt, true, &first_tok, &first_logit, &seed_st, err, sizeof err)) {
            fprintf(stderr, "seed prefill failed: %s\n", err);
            ok = false;
        } else {
            printf("  seed prefill (%zu tok): %.2fs (%.2f t/s) | hits=%u misses=%u\n",
                   n_prompt, seed_st.total_ms / 1000.0, 1000.0 * (double)n_prompt / seed_st.total_ms,
                   seed_st.cache_hits, seed_st.cache_misses);
            if (!nc5f_worker_tile_kv_to_pos(w, tile_kv_pos, err, sizeof err)) {
                fprintf(stderr, "tile_kv_to_pos failed: %s\n", err);
                ok = false;
            }
        }
        if (ok) {
            const size_t probe_pf = (n_prompt >= 512u) ? 512u : n_prompt;
            nc5f_step_stats pf_st{};
            if (!nc5f_worker_prefill(w, prompt, probe_pf, true, &first_tok, &first_logit, &pf_st, err, sizeof err)) {
                fprintf(stderr, "probe prefill at pos=%u failed: %s\n", tile_kv_pos, err);
                ok = false;
            } else {
                printf("  prefill@%u (%zu tok): %.2fs (%.2f t/s) | hits=%u misses=%u (%.1f%%) io_wait=%.1fms | tok0=%u (logit=%.3f)\n",
                       tile_kv_pos, probe_pf, pf_st.total_ms / 1000.0,
                       1000.0 * (double)probe_pf / pf_st.total_ms,
                       pf_st.cache_hits, pf_st.cache_misses,
                       100.0 * (double)pf_st.cache_hits / (double)(pf_st.cache_hits + pf_st.cache_misses + 1u),
                       pf_st.io_wait_ms, first_tok, first_logit);
                uint32_t cur = first_tok;
                uint32_t produced = 1u;
                double tot_ms = 0.0, dft_ms = 0.0, ver_ms = 0.0, io_ms = 0.0, cu_ms = 0.0;
                uint64_t acc_d = 0u, tot_d = 0u, hits = 0u, misses = 0u;
                uint32_t steps = 0u;
                while (produced < n_gen && ok) {
                    if (mtp_k > 0u && nc5f_worker_has_mtp(w)) {
                        nc5f_spec_stats ss{};
                        if (!nc5f_worker_speculate_step(w, cur, mtp_k, &ss, err, sizeof err)) {
                            fprintf(stderr, "decode@%u failed: %s\n", nc5f_worker_seq_pos(w), err);
                            ok = false;
                            break;
                        }
                        tot_ms += ss.total_ms; dft_ms += ss.draft_ms; ver_ms += ss.verify_ms;
                        io_ms += ss.verify_io_wait_ms; cu_ms += ss.mtp_catchup_ms;
                        acc_d += ss.accepted_drafts; tot_d += ss.k_drafted;
                        hits += ss.cache_hits; misses += ss.cache_misses;
                        steps++;
                        for (uint32_t e = 0u; e < ss.emitted_tokens && produced < n_gen; ++e) {
                            cur = ss.emitted_ids[e];
                            produced++;
                        }
                    } else {
                        nc5f_step_stats st{};
                        if (!nc5f_worker_step_token(w, cur, true, nullptr, &st, err, sizeof err)) {
                            fprintf(stderr, "step@%u failed: %s\n", nc5f_worker_seq_pos(w), err);
                            ok = false;
                            break;
                        }
                        tot_ms += st.total_ms; ver_ms += st.total_ms; io_ms += st.io_wait_ms;
                        hits += st.cache_hits; misses += st.cache_misses;
                        steps++;
                        cur = st.next_token_id;
                        produced++;
                    }
                }
                if (ok && produced > 1u && tot_ms > 0.0) {
                    const uint32_t dec_toks = produced - 1u;
                    printf("  decode@%u (%u steps, %u tok, K=%u): %.2f t/s (%.1f ms/tok | %.1f ms/step: dft=%.1f ver=%.1f io=%.1f cu=%.2f) | acc=%.1f%% hit=%.2f%% | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
                           tile_kv_pos, steps, dec_toks, mtp_k,
                           1000.0 * (double)dec_toks / tot_ms, tot_ms / (double)dec_toks,
                           tot_ms / (double)steps, dft_ms / (double)steps, ver_ms / (double)steps,
                           io_ms / (double)steps, cu_ms / (double)steps,
                           tot_d ? (100.0 * (double)acc_d / (double)tot_d) : 0.0,
                           100.0 * (double)hits / (double)(hits + misses + 1u),
                           (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
                           (unsigned long long)nc5f_worker_vm_swap_kib());
                }
            }
        }
        fflush(stdout);
    } else if (ok) {
        ok = run_trial(w, cfg.shortcut_prefetch ? "SHORTCUT_ON" : "SHORTCUT_OFF",
                       prompt, n_prompt, n_gen, sp_arg ? nullptr : ref_ids, sp_arg ? 0u : n_ref, false, batch_prefill, mtp_k, sp_arg);
    }

    nc5f_worker_destroy(w);
    free(prompt);
    free(warm_p);
    return ok ? 0 : 1;
}

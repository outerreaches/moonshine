#include "ling33_architecture.h"
#include "ling33_tokenizer.h"
#include "ling33_worker.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static uint32_t argmax_f32(const float *x, size_t n)
{
    uint32_t bi = 0u;
    float bv = x[0];
    for (size_t i = 1u; i < n; ++i) {
        if (x[i] > bv) { bv = x[i]; bi = static_cast<uint32_t>(i); }
    }
    return bi;
}

static void assert_logits_bit_exact(const std::vector<float> &a, const std::vector<float> &b)
{
    assert(a.size() == LING33_VOCAB_SIZE && b.size() == LING33_VOCAB_SIZE);
    for (size_t i = 0u; i < LING33_VOCAB_SIZE; ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    }
    assert(std::memcmp(a.data(), b.data(), LING33_VOCAB_SIZE * sizeof(float)) == 0);
}

static long read_vm_swap_kib()
{
    FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long val = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, "VmSwap:", 7) == 0) {
            std::sscanf(line + 7, "%ld", &val);
            break;
        }
    }
    std::fclose(f);
    return val;
}

int main(int argc, char **argv)
{
    const char *bundle_dir = nullptr;
    const char *dspark_path = nullptr;
    uint32_t slots = 16u;
    uint32_t max_layers = 0u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bundle") == 0 && i + 1 < argc) bundle_dir = argv[++i];
        else if (std::strcmp(argv[i], "--dspark") == 0 && i + 1 < argc) dspark_path = argv[++i];
        else if (std::strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) max_layers = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else {
            std::fprintf(stderr, "Usage: %s --bundle <dir> --dspark <pack> [--slots N] [--max-layers L]\n", argv[0]);
            return 2;
        }
    }
    if (!bundle_dir || !dspark_path) {
        std::fprintf(stderr, "Usage: %s --bundle <dir> --dspark <pack> [--slots N] [--max-layers L]\n", argv[0]);
        return 2;
    }

    char err[512] = {};

    /* 0. Out-of-range worker configs must fail closed before loading weights */
    {
        ling33_worker *bad_w = nullptr;
        ling33_worker_config bad = {};
        ling33_worker_config_defaults(&bad);
        bad.bundle_dir = bundle_dir;
        bad.max_layers = LING33_LAYER_COUNT + 1u;
        assert(!ling33_worker_create(&bad_w, &bad, err, sizeof err) && bad_w == nullptr);
        ling33_worker_config_defaults(&bad);
        bad.bundle_dir = bundle_dir;
        bad.prefill_chunk = 1025u;
        assert(!ling33_worker_create(&bad_w, &bad, err, sizeof err) && bad_w == nullptr);
        ling33_worker_config_defaults(&bad);
        bad.bundle_dir = bundle_dir;
        bad.max_context = LING33_MAX_CONTEXT + 1u;
        assert(!ling33_worker_create(&bad_w, &bad, err, sizeof err) && bad_w == nullptr);
        ling33_worker_config_defaults(&bad);
        bad.bundle_dir = bundle_dir;
        bad.slots_per_layer = LING33_ROUTED_EXPERTS + 1u;
        assert(!ling33_worker_create(&bad_w, &bad, err, sizeof err) && bad_w == nullptr);
        ling33_worker_config_defaults(&bad);
        bad.bundle_dir = bundle_dir;
        bad.dspark_p_min = std::numeric_limits<float>::quiet_NaN();
        assert(!ling33_worker_create(&bad_w, &bad, err, sizeof err) && bad_w == nullptr);
    }

    ling33_tokenizer *tok = nullptr;
    const std::string tok_path = std::string(bundle_dir) + "/tokenizer.json";
    if (!ling33_tokenizer_create_file(&tok, tok_path.c_str(), err, sizeof err)) {
        std::fprintf(stderr, "ling33_tokenizer_create_file failed: %s\n", err);
        return 1;
    }
    const char *prompt = "Count from 1 to 10 separated by commas: 1, 2, 3,";
    ling33_chat_message msg = {};
    msg.role = "user";
    msg.content = prompt;
    msg.content_size = std::strlen(prompt);
    ling33_chat_options opts = { false, true, true };
    ergo_token_buffer tb = { nullptr, 0u, 0u };
    if (!ling33_tokenizer_render_chat(tok, &msg, 1u, &opts, &tb, err, sizeof err)) {
        std::fprintf(stderr, "render_chat failed: %s\n", err);
        ling33_tokenizer_destroy(tok);
        return 1;
    }
    const uint32_t P = static_cast<uint32_t>(tb.count);
    assert(P >= 8u);

    ling33_worker_config cfg = {};
    ling33_worker_config_defaults(&cfg);
    cfg.bundle_dir       = bundle_dir;
    cfg.dspark_pack_path = dspark_path;
    cfg.dspark_p_min     = 0.0f;
    cfg.max_context      = P + 4u;
    cfg.prefill_chunk    = 2u;
    cfg.slots_per_layer  = slots;
    cfg.max_layers       = max_layers;
    cfg.disk_embed       = true;

    ling33_worker *w = nullptr;
    if (!ling33_worker_create(&w, &cfg, err, sizeof err)) {
        std::fprintf(stderr, "ling33_worker_create failed: %s\n", err);
        ergo_token_buffer_free(&tb);
        ling33_tokenizer_destroy(tok);
        return 1;
    }

    std::puts("=== test_ling33_worker_state ===");
    std::puts("  [0] Out-of-range worker configs rejected before load: OK");
    std::vector<float> logits_a(LING33_VOCAB_SIZE), logits_b(LING33_VOCAB_SIZE);

    /* 1. Prefill P tokens -> pos = P, dspark_injected_pos = P, then snapshot */
    assert(ling33_worker_forward(w, tb.ids, P, true, logits_a.data(), nullptr, err, sizeof err));
    ling33_worker_stats st = {};
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P);
    assert(st.dspark_injected_pos == P);
    const uint32_t anchor = argmax_f32(logits_a.data(), LING33_VOCAB_SIZE);
    assert(ling33_worker_snapshot_state(w, err, sizeof err));
    std::printf("  [1] Prefill %u tok -> pos=%u dspark_pos=%u anchor=%u snapshot=OK\n",
                P, st.seq_pos, st.dspark_injected_pos, anchor);

    /* 2. Rejected multi-chunk forward on overflow (P + 5 > P + 4 with chunk=2) must NOT consume any tokens */
    const uint32_t ovf_toks[5] = { 10u, 20u, 30u, 40u, 50u };
    err[0] = '\0';
    assert(!ling33_worker_forward(w, ovf_toks, 5u, false, nullptr, nullptr, err, sizeof err));
    assert(std::strstr(err, "context overflow") != nullptr);
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P && st.dspark_injected_pos == P);
    std::printf("  [2] Overflow reject (T=5 at pos=%u/%u, chunk=2): pos=%u dspark_pos=%u err=\"%s\"\n",
                P, P + 4u, st.seq_pos, st.dspark_injected_pos, err);

    /* 3. Rejected multi-chunk forward with bad token ID in chunk 2 must NOT consume chunk 1 */
    const uint32_t bad_toks[4] = { 11u, 22u, 33u, LING33_VOCAB_SIZE };
    err[0] = '\0';
    assert(!ling33_worker_forward(w, bad_toks, 4u, false, nullptr, nullptr, err, sizeof err));
    assert(std::strstr(err, "out of vocab") != nullptr);
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P && st.dspark_injected_pos == P);
    std::printf("  [3] Bad token reject (chunk 2 OOV): pos=%u dspark_pos=%u err=\"%s\"\n",
                st.seq_pos, st.dspark_injected_pos, err);

    /* 4. Rejected spec_step with bad anchor_tok must NOT mutate state */
    uint32_t emit_bad[6] = {}, n_em = 0u, n_dr = 0u, n_ac = 0u;
    err[0] = '\0';
    assert(!ling33_worker_spec_step(w, LING33_VOCAB_SIZE, 4u, emit_bad, &n_em, &n_dr, &n_ac, err, sizeof err));
    assert(std::strstr(err, "out of vocab") != nullptr);
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P && st.dspark_injected_pos == P);
    std::printf("  [4] Bad anchor reject in spec_step: pos=%u dspark_pos=%u err=\"%s\"\n",
                st.seq_pos, st.dspark_injected_pos, err);

    /* 5. Run clean speculative step at pos=P (real prompt exercises DSpark proposals & acceptance) */
    uint32_t emit_ref[6] = {}, n_em_ref = 0u, n_dr_ref = 0u, n_ac_ref = 0u;
    assert(ling33_worker_spec_step(w, anchor, 4u, emit_ref, &n_em_ref, &n_dr_ref, &n_ac_ref, err, sizeof err));
    assert(n_em_ref >= 1u && n_em_ref <= 4u);
    assert(n_dr_ref == 3u); /* max_context=P+4, pos0=P -> max_draft = min(5, 4-1, 4-1) = 3 */
    assert(n_ac_ref > 0u);  /* real counting prompt must accept >= 1 draft token */
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P + n_em_ref && st.dspark_injected_pos == P + n_em_ref);
    std::printf("  [5] Baseline spec_step at pos=%u: drafted=%u accepted=%u emitted=%u new_pos=%u dspark_pos=%u\n",
                P, n_dr_ref, n_ac_ref, n_em_ref, st.seq_pos, st.dspark_injected_pos);

    /* 6. Restore snapshot to pos=P, advance with 4 DIFFERENT tokens to pos=P+4 (dirtying target + drafter ring),
     *    restore snapshot again, verify BOTH seq_pos AND dspark_injected_pos return to P, and verify spec_step
     *    produces BIT-IDENTICAL proposals, acceptance, and emissions! */
    assert(ling33_worker_restore_state(w, err, sizeof err));
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P && st.dspark_injected_pos == P);

    const uint32_t alt_toks[4] = { 9999u, 8888u, 7777u, 6666u };
    assert(ling33_worker_forward(w, alt_toks, 4u, false, logits_a.data(), nullptr, err, sizeof err));
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P + 4u && st.dspark_injected_pos == P + 4u);

    assert(ling33_worker_restore_state(w, err, sizeof err));
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P && st.dspark_injected_pos == P);

    uint32_t emit_got[6] = {}, n_em_got = 0u, n_dr_got = 0u, n_ac_got = 0u;
    assert(ling33_worker_spec_step(w, anchor, 4u, emit_got, &n_em_got, &n_dr_got, &n_ac_got, err, sizeof err));
    assert(n_dr_got == n_dr_ref);
    assert(n_ac_got == n_ac_ref);
    assert(n_em_got == n_em_ref);
    for (uint32_t i = 0u; i < n_em_ref; ++i) assert(emit_got[i] == emit_ref[i]);
    std::printf("  [6] Restore after pos->%u dirtying: pos=%u dspark_pos=%u spec_step BIT-EXACT (drafted=%u accepted=%u emitted=%u)\n",
                P + 4u, P, P, n_dr_got, n_ac_got, n_em_got);

    /* 7. Restore again and verify forward logits match byte-for-byte across repeated restores */
    assert(ling33_worker_restore_state(w, err, sizeof err));
    assert(ling33_worker_forward(w, alt_toks, 4u, false, logits_b.data(), nullptr, err, sizeof err));
    assert_logits_bit_exact(logits_a, logits_b);
    std::puts("  [7] Repeated restore forward parity: BIT-EXACT (finite + memcmp==0)");

    /* 8. Reset must clear snapshot & drafter pos so restore_state fails closed */
    assert(ling33_worker_reset_state(w, err, sizeof err));
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == 0u && st.dspark_injected_pos == 0u);
    assert(!ling33_worker_restore_state(w, err, sizeof err));
    std::printf("  [8] Reset clears snapshot: pos=%u dspark_pos=%u restore rejected\n",
                st.seq_pos, st.dspark_injected_pos);

    /* 9. Healthy draft-rejection rollback check: synthetic out-of-distribution sequence triggers
     *    n_accepted < n_drafted, exercising the within-round KDA/conv/CSA rollback copies,
     *    and verifying post-rollback next-step logits match T=1 serial forward byte-for-byte! */
    const uint32_t rej_init[12] = { 100u, 200u, 300u, 400u, 500u, 600u, 700u, 800u, 900u, 1000u, 1100u, 1200u };
    assert(ling33_worker_forward(w, rej_init, 12u, true, logits_a.data(), nullptr, err, sizeof err));
    const uint32_t rej_anchor = argmax_f32(logits_a.data(), LING33_VOCAB_SIZE);
    assert(ling33_worker_snapshot_state(w, err, sizeof err));

    uint32_t emit_rej[6] = {}, n_em_rej = 0u, n_dr_rej = 0u, n_ac_rej = 0u;
    assert(ling33_worker_spec_step(w, rej_anchor, 6u, emit_rej, &n_em_rej, &n_dr_rej, &n_ac_rej, err, sizeof err));
    assert(n_dr_rej == 5u);
    assert(n_ac_rej < n_dr_rej); /* must actually exercise the draft-rejection rollback path */
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == 12u + n_em_rej && st.dspark_injected_pos == 12u + n_em_rej);
    /* Feed the newly emitted un-consumed token to test post-rollback recurrent state */
    const uint32_t follow_tok = emit_rej[n_ac_rej];
    assert(ling33_worker_forward(w, &follow_tok, 1u, false, logits_a.data(), nullptr, err, sizeof err));

    /* Replay exact same committed tokens serially from snapshot and assert byte-exact logits */
    assert(ling33_worker_restore_state(w, err, sizeof err));
    assert(ling33_worker_forward(w, &rej_anchor, 1u, false, nullptr, nullptr, err, sizeof err));
    for (uint32_t i = 0u; i < n_ac_rej; ++i) {
        assert(ling33_worker_forward(w, &emit_rej[i], 1u, false, nullptr, nullptr, err, sizeof err));
    }
    assert(ling33_worker_forward(w, &follow_tok, 1u, false, logits_b.data(), nullptr, err, sizeof err));
    assert_logits_bit_exact(logits_a, logits_b);
    std::printf("  [9] Healthy draft-rejection rollback (drafted=%u accepted=%u): post-rollback logits BIT-EXACT | VmSwap=%ld KiB\n",
                n_dr_rej, n_ac_rej, read_vm_swap_kib());

    /* 10. Host-RAM session export / import bit-exact parity (used by ling33_server LRU cache) */
    assert(ling33_worker_reset_state(w, err, sizeof err));
    assert(ling33_worker_forward(w, tb.ids, P, true, logits_a.data(), nullptr, err, sizeof err));
    const uint32_t sess_anchor = argmax_f32(logits_a.data(), LING33_VOCAB_SIZE);
    ling33_session_snapshot *sess = nullptr;
    assert(ling33_worker_export_session(w, &sess, err, sizeof err) && sess != nullptr);
    const size_t est_bytes = ling33_worker_estimate_session_bytes(P, true);
    assert(ling33_session_snapshot_bytes(sess) == est_bytes);
    assert(ling33_session_snapshot_seq_pos(sess) == P);

    /* Advance baseline from P with 1 token and record reference logits */
    assert(ling33_worker_forward(w, &sess_anchor, 1u, false, logits_a.data(), nullptr, err, sizeof err));

    /* Completely wipe & dirty worker with unrelated tokens, then import session back */
    assert(ling33_worker_reset_state(w, err, sizeof err));
    assert(ling33_worker_forward(w, alt_toks, 4u, true, nullptr, nullptr, err, sizeof err));
    assert(ling33_worker_import_session(w, sess, err, sizeof err));
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P && st.dspark_injected_pos == P && !st.needs_recovery);
    assert(ling33_worker_forward(w, &sess_anchor, 1u, false, logits_b.data(), nullptr, err, sizeof err));
    assert_logits_bit_exact(logits_a, logits_b);
    std::printf("  [10] Host-RAM session export/import (%.1f MiB @ pos=%u): post-import logits BIT-EXACT\n",
                static_cast<double>(est_bytes) / (1024.0 * 1024.0), P);

    /* 11. Lossless T>0 sampled DSpark verification (reproducible with same seed across session import) */
    assert(ling33_worker_import_session(w, sess, err, sizeof err));
    uint64_t rng1 = UINT64_C(42);
    ling33_spec_sample_params sp1 = { 0.8f, 0.95f, 20u, &rng1 };
    uint32_t semit1[6] = {}, sn_em1 = 0u, sn_dr1 = 0u, sn_ac1 = 0u;
    assert(ling33_worker_spec_step_ex(w, sess_anchor, 4u, &sp1, semit1, &sn_em1, &sn_dr1, &sn_ac1, err, sizeof err));
    assert(sn_em1 >= 1u && sn_em1 <= 4u && sn_dr1 == 3u);
    for (uint32_t i = 0u; i < sn_em1; ++i) assert(semit1[i] < LING33_VOCAB_SIZE);
    ling33_worker_get_stats(w, &st);
    assert(st.seq_pos == P + sn_em1 && st.dspark_injected_pos == P + sn_em1 && !st.needs_recovery);

    /* Re-import same session and re-run with same seed=42 -> must be bit-identical */
    assert(ling33_worker_import_session(w, sess, err, sizeof err));
    uint64_t rng2 = UINT64_C(42);
    ling33_spec_sample_params sp2 = { 0.8f, 0.95f, 20u, &rng2 };
    uint32_t semit2[6] = {}, sn_em2 = 0u, sn_dr2 = 0u, sn_ac2 = 0u;
    assert(ling33_worker_spec_step_ex(w, sess_anchor, 4u, &sp2, semit2, &sn_em2, &sn_dr2, &sn_ac2, err, sizeof err));
    assert(sn_em2 == sn_em1 && sn_dr2 == sn_dr1 && sn_ac2 == sn_ac1 && rng2 == rng1);
    for (uint32_t i = 0u; i < sn_em1; ++i) assert(semit2[i] == semit1[i]);
    std::printf("  [11] Lossless T=0.8 sampled DSpark (seed=42, drafted=%u accepted=%u emitted=%u): REPRODUCIBLE | VmSwap=%ld KiB\n",
                sn_dr1, sn_ac1, sn_em1, read_vm_swap_kib());
    ling33_session_snapshot_destroy(sess);

    ling33_worker_destroy(w);
    ergo_token_buffer_free(&tb);
    ling33_tokenizer_destroy(tok);
    std::puts("test_ling33_worker_state: ALL PASSED");
    return 0;
}

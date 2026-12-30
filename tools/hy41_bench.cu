#include "hy41_architecture.h"
#include "hy41_tokenizer.h"
#include "hy41_vision.h"
#include "hy41_worker.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <unistd.h>
#include <vector>

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --bundle <dir>       Moonshine HY41 bundle directory (manifest.json + *.hy41)\n"
            "  --engram <path>      Optional explicit path to engram.hy41\n"
            "  --synthetic          Run weight-free 42-layer synthetic self-test & benchmark\n"
            "  --prompt <text>      User prompt (rendered with Hy4.1 chat template)\n"
            "  --raw-prompt <text>  Raw prompt (encoded directly without chat template)\n"
            "  --image <path>       Optional image file (PNG/JPEG/GIF/BMP) encoded via vision.hy41\n"
            "  --vision-on-demand   Load vision.hy41 on demand (0 B idle GPU RAM)\n"
            "  --tokens <csv>       Explicit comma-separated token IDs (e.g. 120000,42,99)\n"
            "  --max-ctx <N>        KV cache max context (default 32768)\n"
            "  --chunk <N>          Prefill chunk size (default 512)\n"
            "  --expert-cache-gib N BF16 expert GPU cache budget in GiB (0 = auto)\n"
            "  --exact-attn         Use exact F32 prefill attention instead of FP16-WMMA FlashMLA\n"
            "  --fast-attn          Use FP16-WMMA FlashMLA prefill attention (default)\n"
            "  --gen <N>            Number of greedy decode tokens (default 32)\n"
            "  --no-think           Set reasoning_effort=no_think\n"
            "  --no-engram          Disable 4-layer SSD Engram (ablation / bring-up)\n"
            "  --engram-bf16-eps    Use bf16_eps (SGLang eager) instead of FLT_EPSILON for Engram Q/K norm\n"
            "  --engram-buffered    Use buffered pread instead of O_DIRECT + io_uring\n"
            "  --no-dfly            Disable DFly2.1 speculative decoding (1-tok base decode)\n"
            "  --dfly-k <1..7>      DFly2.1 draft tokens per step (default 7)\n"
            "  --dfly-conf <f>      DFly2.1 confidence early-trim threshold (default 0.50)\n"
            "  --verify-dfly        Run BOTH 1-tok base decode and DFly2.1 on same prompt & compare\n"
            "  --quiet              Reduce stderr diagnostics\n",
            prog);
}

static bool parse_csv_tokens(const char *csv, std::vector<uint32_t> &out)
{
    const char *p = csv;
    while (*p) {
        char *end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) return false;
        out.push_back(static_cast<uint32_t>(v));
        p = end;
        if (*p == ',') ++p;
        else if (*p != '\0') return false;
    }
    return !out.empty();
}

static int run_synthetic_selftest(uint32_t max_ctx, uint32_t chunk_size, uint32_t n_gen, bool fast_prefill_attn)
{
    char err[256];
    if (max_ctx != 0u && max_ctx < 12u) {
        fprintf(stderr, "synthetic self-test requires --max-ctx >= 12 for prompt and slot resume\n");
        return 2;
    }
    hy41_worker *w = nullptr;
    if (!hy41_worker_create_synthetic_ex(&w, max_ctx, chunk_size, fast_prefill_attn, err, sizeof err)) {
        fprintf(stderr, "hy41_worker_create_synthetic_ex failed: %s\n", err);
        return 1;
    }
    hy41_worker_info info;
    hy41_worker_get_info(w, &info);
    if (info.fast_prefill_attn != fast_prefill_attn) {
        fprintf(stderr, "FAIL: synthetic worker fast_prefill_attn=%d != requested %d\n",
                (int)info.fast_prefill_attn, (int)fast_prefill_attn);
        hy41_worker_destroy(w);
        return 1;
    }
    printf("hy41_bench [synthetic]: 42 layers (12 DSA / 30 SWA / 4 Engram / L0 dense / 41 INT4 LatentMoE, %u KV slots, attn=%s)\n"
           "  GPU static=%.2f MiB experts=%.2f MiB kv=%.2f MiB scratch=%.2f MiB\n",
           info.kv_slots,
           info.fast_prefill_attn ? "fp16-wmma" : "f32",
           static_cast<double>(info.static_gpu_bytes) / (1024.0 * 1024.0),
           static_cast<double>(info.experts_gpu_bytes) / (1024.0 * 1024.0),
           static_cast<double>(info.kv_gpu_bytes) / (1024.0 * 1024.0),
           static_cast<double>(info.scratch_gpu_bytes) / (1024.0 * 1024.0));

    /* 1. Verify chunked prefill (11 tokens across misaligned 4-token IndexPool boundaries)
     *    matches 1-by-1 token decode! */
    const uint32_t prompt[11] = { 17u, 42u, 108u, 255u, 7u, 99u, 301u, 12u, 64u, 511u, 88u };
    std::vector<float> logits_chunk(1024u), logits_step(1024u);
    uint32_t id_chunk = 0u, id_step = 0u;
    float val_chunk = 0.0f, val_step = 0.0f;
    hy41_forward_stats st_pf;

    if (!hy41_worker_forward(w, prompt, 11u, logits_chunk.data(), &id_chunk, &val_chunk, &st_pf, err, sizeof err)) {
        fprintf(stderr, "synthetic prefill failed: %s\n", err);
        hy41_worker_destroy(w);
        return 1;
    }

    /* 1b. Verify multi-slot KV isolation: run a completely different prompt in slot 1,
     *     then switch back to slot 0 and verify next decode matches! */
    const uint32_t prompt_b[7] = { 900u, 800u, 700u, 600u, 500u, 400u, 300u };
    uint32_t id_b = 0u;
    if (!hy41_worker_select_slot(w, 1u) ||
        !hy41_worker_forward(w, prompt_b, 7u, nullptr, &id_b, nullptr, nullptr, err, sizeof err) ||
        !hy41_worker_select_slot(w, 0u)) {
        fprintf(stderr, "synthetic multi-slot switch failed: %s\n", err);
        hy41_worker_destroy(w);
        return 1;
    }
    uint32_t id_after_slot1 = 0u;
    if (!hy41_worker_forward(w, &id_chunk, 1u, nullptr, &id_after_slot1, nullptr, nullptr, err, sizeof err)) {
        fprintf(stderr, "synthetic slot-0 resume failed: %s\n", err);
        hy41_worker_destroy(w);
        return 1;
    }

    /* 1c. Verify hy41_worker_rewind across an IndexPool 4-token group boundary matches! */
    const uint32_t room    = (info.max_context > 12u) ? (info.max_context - 12u) : 0u;
    const uint32_t extra_n = (room < 4u) ? room : 4u;
    if (extra_n > 0u) {
        const uint32_t extra[4] = { 101u, 202u, 303u, 404u };
        uint32_t id_dummy = 0u;
        if (!hy41_worker_forward(w, extra, extra_n, nullptr, &id_dummy, nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "synthetic extra forward failed: %s\n", err);
            hy41_worker_destroy(w);
            return 1;
        }
    }
    const uint32_t cur_pos = 12u + extra_n;
    const uint32_t prev2_11[2] = { prompt[9], prompt[10] };
    if (hy41_worker_rewind(w, cur_pos + 1u, prev2_11, err, sizeof err)) {
        fprintf(stderr, "FAIL: forward rewind %u > %u must fail closed\n", cur_pos + 1u, cur_pos);
        hy41_worker_destroy(w);
        return 1;
    }
    if (!hy41_worker_rewind(w, 11u, prev2_11, err, sizeof err)) {
        fprintf(stderr, "synthetic rewind %u -> 11 failed: %s\n", cur_pos, err);
        hy41_worker_destroy(w);
        return 1;
    }
    uint32_t id_after_rewind = 0u;
    if (!hy41_worker_forward(w, &id_chunk, 1u, nullptr, &id_after_rewind, nullptr, nullptr, err, sizeof err)) {
        fprintf(stderr, "synthetic post-rewind forward failed: %s\n", err);
        hy41_worker_destroy(w);
        return 1;
    }
    if (id_after_rewind != id_after_slot1) {
        fprintf(stderr, "FAIL: post-rewind token mismatch (%u vs %u)\n", id_after_rewind, id_after_slot1);
        hy41_worker_destroy(w);
        return 1;
    }

    /* 1d. Verify bit-exact RAM KV export/import + delta-append NVMe park/restore + CRC fail-closed! */
    if (info.max_context >= 20u) {
        const uint32_t tail4[4] = { 101u, 202u, 303u, 404u };
        const uint32_t probe17  = 505u;
        std::vector<float> ref12(1024u), ref17(1024u), got12(1024u), got17(1024u);

        hy41_worker_reset(w);
        if (!hy41_worker_forward(w, prompt, 11u, nullptr, nullptr, nullptr, nullptr, err, sizeof err) ||
            !hy41_worker_forward(w, &id_chunk, 1u, ref12.data(), nullptr, nullptr, nullptr, err, sizeof err) ||
            !hy41_worker_forward(w, tail4, 4u, nullptr, nullptr, nullptr, nullptr, err, sizeof err) ||
            !hy41_worker_forward(w, &probe17, 1u, ref17.data(), nullptr, nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "synthetic KV park reference failed: %s\n", err);
            hy41_worker_destroy(w);
            return 1;
        }

        /* Moving a secondary to slot zero must preserve the partial IndexPool group,
         * SWA ring and Engram history even when replacing an unrelated history. */
        if (!hy41_worker_select_slot(w, 1u)) {
            hy41_worker_destroy(w);
            return 1;
        }
        hy41_worker_reset(w);
        if (!hy41_worker_forward(w, prompt, 11u, nullptr, nullptr, nullptr, nullptr, err, sizeof err) ||
            !hy41_worker_select_slot(w, 0u) ||
            !hy41_worker_promote_slot(w, 1u, err, sizeof err) ||
            !hy41_worker_forward(w, &id_chunk, 1u, got12.data(), nullptr, nullptr, nullptr, err, sizeof err) ||
            memcmp(got12.data(), ref12.data(), ref12.size() * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: secondary KV promotion or logit parity: %s\n", err);
            hy41_worker_destroy(w);
            return 1;
        }

        /* RAM round-trip at unaligned pos=11 */
        hy41_worker_reset(w);
        hy41_kv_snapshot *ram_snap = nullptr;
        if (!hy41_worker_forward(w, prompt, 11u, nullptr, nullptr, nullptr, nullptr, err, sizeof err) ||
            !hy41_worker_export_slot_ram(w, &ram_snap, err, sizeof err)) {
            fprintf(stderr, "synthetic RAM KV export failed: %s\n", err);
            hy41_worker_destroy(w);
            return 1;
        }
        hy41_worker_reset(w);
        if (!hy41_worker_import_slot_ram(w, ram_snap, err, sizeof err) ||
            !hy41_worker_forward(w, &id_chunk, 1u, got12.data(), nullptr, nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "synthetic RAM KV import failed: %s\n", err);
            hy41_kv_snapshot_free(ram_snap);
            hy41_worker_destroy(w);
            return 1;
        }
        if (memcmp(got12.data(), ref12.data(), ref12.size() * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: RAM KV park/restore logits differed from reference!\n");
            hy41_kv_snapshot_free(ram_snap);
            hy41_worker_destroy(w);
            return 1;
        }

        /* NVMe initial spill from RAM snapshot + clean-skip + delta-append [11..16) + CRC fail-closed */
        char tmpl[] = "/tmp/hy41-kvpark-XXXXXX";
        char *tdir = mkdtemp(tmpl);
        if (!tdir) {
            fprintf(stderr, "FAIL: mkdtemp for KV park test failed\n");
            hy41_kv_snapshot_free(ram_snap);
            hy41_worker_destroy(w);
            return 1;
        }
        const std::string base = std::string(tdir) + "/slot0";
        hy41_kv_disk_state dstate;
        memset(&dstate, 0, sizeof dstate);
        uint64_t wr1 = 0u, sv1 = 0u, wr_clean = 0u, sv_clean = 0u, wr_delta = 0u, sv_delta = 0u;
        bool disk_ok = hy41_kv_snapshot_spill_disk(ram_snap, base.c_str(), &dstate, &wr1, &sv1, err, sizeof err) &&
                       wr1 > 0u && sv1 == 0u && dstate.synced_pos == 11u && dstate.frame_count == 1u && dstate.meta_synced;
        if (disk_ok) {
            disk_ok = hy41_kv_snapshot_spill_disk(ram_snap, base.c_str(), &dstate, &wr_clean, &sv_clean, err, sizeof err) &&
                      wr_clean == 0u && sv_clean > 0u;
        }
        hy41_kv_snapshot_free(ram_snap);
        ram_snap = nullptr;

        if (disk_ok) {
            hy41_worker_reset(w);
            disk_ok = hy41_worker_restore_slot_disk(w, base.c_str(), &dstate, err, sizeof err) &&
                      hy41_worker_forward(w, &id_chunk, 1u, got12.data(), nullptr, nullptr, nullptr, err, sizeof err) &&
                      (memcmp(got12.data(), ref12.data(), ref12.size() * sizeof(float)) == 0);
        }
        if (disk_ok) {
            dstate.meta_synced = false;
            disk_ok = hy41_worker_forward(w, tail4, 4u, nullptr, nullptr, nullptr, nullptr, err, sizeof err) &&
                      hy41_worker_park_slot_disk(w, base.c_str(), &dstate, &wr_delta, &sv_delta, err, sizeof err) &&
                      dstate.synced_pos == 16u && dstate.frame_count == 2u && sv_delta > 0u;
        }
        if (disk_ok) {
            hy41_worker_reset(w);
            disk_ok = hy41_worker_restore_slot_disk(w, base.c_str(), &dstate, err, sizeof err) &&
                      hy41_worker_forward(w, &probe17, 1u, got17.data(), nullptr, nullptr, nullptr, err, sizeof err) &&
                      (memcmp(got17.data(), ref17.data(), ref17.size() * sizeof(float)) == 0);
        }
        /* Flip one bit in .kv and verify CRC64 rejects corruption fail-closed! */
        if (disk_ok) {
            const std::string kv_p = base + ".kv";
            FILE *fp = fopen(kv_p.c_str(), "r+b");
            if (fp) {
                fseek(fp, 64, SEEK_SET);
                int b = fgetc(fp);
                if (b >= 0) {
                    fseek(fp, 64, SEEK_SET);
                    fputc(b ^ 0x55, fp);
                }
                fclose(fp);
            }
            hy41_kv_disk_state bad_st;
            char cerr[128] = "";
            if (hy41_worker_restore_slot_disk(w, base.c_str(), &bad_st, cerr, sizeof cerr)) {
                fprintf(stderr, "FAIL: corrupted KV disk file was accepted!\n");
                disk_ok = false;
            }
        }
        (void)unlink((base + ".kv").c_str());
        (void)unlink((base + ".meta").c_str());
        (void)unlink((base + ".meta.tmp").c_str());
        (void)rmdir(tdir);
        if (!disk_ok) {
            fprintf(stderr, "FAIL: synthetic NVMe delta-park round-trip failed (%s)\n", err);
            hy41_worker_destroy(w);
            return 1;
        }
        printf("  RAM + delta-append NVMe KV park/restore parity (clean-skip=0B, delta saved=%" PRIu64 " B, CRC fail-closed): OK\n",
               sv_delta);
    }

    hy41_worker_reset(w);
    for (uint32_t i = 0u; i < 11u; ++i) {
        const bool last = (i == 10u);
        if (!hy41_worker_forward(w, &prompt[i], 1u, last ? logits_step.data() : nullptr,
                                 last ? &id_step : nullptr, last ? &val_step : nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "synthetic 1-by-1 step %u failed: %s\n", i, err);
            hy41_worker_destroy(w);
            return 1;
        }
    }

    double max_diff = 0.0;
    for (size_t i = 0u; i < logits_chunk.size(); ++i) {
        if (!isfinite(logits_chunk[i]) || !isfinite(logits_step[i])) {
            fprintf(stderr, "FAIL: non-finite logit at %zu\n", i);
            hy41_worker_destroy(w);
            return 1;
        }
        double d = fabs(static_cast<double>(logits_chunk[i]) - static_cast<double>(logits_step[i]));
        if (d > max_diff) max_diff = d;
    }
    printf("  11-tok prefill vs 1-by-1 decode: id_chunk=%u (%.5f) vs id_step=%u (%.5f), max_logit_diff=%.6e\n",
           id_chunk, val_chunk, id_step, val_step, max_diff);
    if (max_diff > 5e-2) {
        fprintf(stderr, "FAIL: prefill vs 1-by-1 decode diverged (%.6e)\n", max_diff);
        hy41_worker_destroy(w);
        return 1;
    }

    /* 2. Run greedy decode benchmark for n_gen tokens and check slot-0 resume parity on step 0. */
    const uint32_t decode_room = info.max_context - static_cast<uint32_t>(sizeof(prompt) / sizeof(prompt[0]));
    if (n_gen > decode_room) {
        fprintf(stderr, "synthetic decode limited to %u of %u requested steps for context %u\n",
                decode_room, n_gen, info.max_context);
        n_gen = decode_room;
    }
    uint32_t cur_tok = id_step;
    double dec_ms = 0.0;
    for (uint32_t g = 0u; g < n_gen; ++g) {
        hy41_forward_stats st;
        if (!hy41_worker_forward(w, &cur_tok, 1u, nullptr, &cur_tok, &val_step, &st, err, sizeof err)) {
            fprintf(stderr, "synthetic decode step %u failed: %s\n", g, err);
            hy41_worker_destroy(w);
            return 1;
        }
        if (g == 0u && cur_tok != id_after_slot1) {
            fprintf(stderr, "FAIL: multi-slot isolation mismatch (%u vs %u)\n", cur_tok, id_after_slot1);
            hy41_worker_destroy(w);
            return 1;
        }
        if (g >= 2u) dec_ms += st.total_ms;
    }
    printf("  prefill: 11 tok in %.2f ms (%.2f tok/s) | ",
           st_pf.total_ms, 1000.0 * 11.0 / st_pf.total_ms);
    if (n_gen > 2u) {
        const uint32_t measured = n_gen - 2u;
        const double tps = (dec_ms > 0.0) ? (1000.0 * static_cast<double>(measured) / dec_ms) : 0.0;
        printf("decode(%u steady): %.2f ms/tok (%.2f tok/s)",
               measured, dec_ms / static_cast<double>(measured), tps);
    } else {
        printf("decode(0 steady): n/a");
    }
    printf(" | multi-slot=OK\n");
    printf("hy41_bench [synthetic]: PASS\n");
    hy41_worker_destroy(w);
    return 0;
}

static bool run_base_decode(hy41_worker                 *w,
                            const std::vector<uint32_t> &prompt_ids,
                            const float                 *vis_embeds,
                            uint32_t                     vis_count,
                            const int32_t               *pos_xyz,
                            bool                         has_mrope,
                            int32_t                      mrope_delta,
                            uint32_t                     n_gen,
                            std::vector<uint32_t>       &generated,
                            double                      *out_pf_ms,
                            double                      *out_dec_ms,
                            double                      *out_dec_io_ms,
                            uint64_t                    *out_dec_rows,
                            char                        *err,
                            size_t                       err_sz)
{
    generated.clear();
    hy41_worker_reset(w);
    uint32_t next_id = 0u;
    float next_val = 0.0f;
    hy41_forward_stats pf_st;
    if (!hy41_worker_forward_multimodal(w, prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
                                        vis_embeds, vis_count, pos_xyz, has_mrope, mrope_delta,
                                        nullptr, &next_id, &next_val, &pf_st, err, err_sz)) {
        return false;
    }
    *out_pf_ms = pf_st.total_ms;
    generated.push_back(next_id);
    double dec_ms = 0.0, dec_io = 0.0;
    uint64_t dec_rows = 0u;
    for (uint32_t step = 1u; step < n_gen; ++step) {
        if (hy41_token_is_stop(next_id)) break;
        hy41_forward_stats st;
        if (!hy41_worker_forward(w, &next_id, 1u, nullptr, &next_id, &next_val, &st, err, err_sz)) {
            return false;
        }
        generated.push_back(next_id);
        dec_ms   += st.total_ms;
        dec_io   += st.engram_io_ms;
        dec_rows += st.engram_rows_read;
    }
    *out_dec_ms    = dec_ms;
    *out_dec_io_ms = dec_io;
    *out_dec_rows  = dec_rows;
    return true;
}

static bool run_dfly_decode(hy41_worker                 *w,
                            const std::vector<uint32_t> &prompt_ids,
                            const float                 *vis_embeds,
                            uint32_t                     vis_count,
                            const int32_t               *pos_xyz,
                            bool                         has_mrope,
                            int32_t                      mrope_delta,
                            uint32_t                     n_gen,
                            uint32_t                     dfly_k,
                            float                        dfly_conf,
                            std::vector<uint32_t>       &generated,
                            double                      *out_pf_ms,
                            double                      *out_dec_ms,
                            double                      *out_draft_ms,
                            double                      *out_verify_ms,
                            double                      *out_io_ms,
                            uint32_t                    *out_steps,
                            uint32_t                    *out_drafted,
                            uint32_t                    *out_accepted,
                            char                        *err,
                            size_t                       err_sz)
{
    generated.clear();
    hy41_worker_reset(w);
    uint32_t bonus_tok = 0u;
    hy41_forward_stats pf_st;
    if (!hy41_worker_forward_multimodal(w, prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
                                        vis_embeds, vis_count, pos_xyz, has_mrope, mrope_delta,
                                        nullptr, &bonus_tok, nullptr, &pf_st, err, err_sz)) {
        return false;
    }
    *out_pf_ms = pf_st.total_ms;
    generated.push_back(bonus_tok);

    hy41_spec_params sp;
    hy41_spec_params_init(&sp);
    sp.max_draft   = dfly_k;
    sp.conf_thresh = dfly_conf;

    double draft_ms = 0.0, verify_ms = 0.0, io_ms = 0.0;
    uint32_t steps = 0u, tot_drafted = 0u, tot_accepted = 0u;
    bool stopped = hy41_token_is_stop(bonus_tok);

    while (!stopped && generated.size() < n_gen) {
        const uint32_t rem = n_gen - static_cast<uint32_t>(generated.size());
        sp.max_draft = (rem < dfly_k) ? rem : dfly_k;
        hy41_spec_step_result sr;
        if (!hy41_worker_spec_decode_step(w, bonus_tok, &sp, &sr, err, err_sz)) return false;
        steps++;
        tot_drafted  += sr.drafted_count;
        tot_accepted += sr.accepted_count;
        draft_ms     += sr.draft_ms;
        verify_ms    += sr.verify_ms;
        io_ms        += sr.engram_io_ms;
        for (uint32_t i = 0u; i < sr.emitted_count && generated.size() < n_gen; ++i) {
            const uint32_t tok = sr.out_tokens[i];
            generated.push_back(tok);
            if (hy41_token_is_stop(tok)) {
                stopped = true;
                break;
            }
        }
        bonus_tok = sr.out_tokens[sr.emitted_count - 1u];
    }

    *out_dec_ms    = draft_ms + verify_ms;
    *out_draft_ms  = draft_ms;
    *out_verify_ms = verify_ms;
    *out_io_ms     = io_ms;
    *out_steps     = steps;
    *out_drafted   = tot_drafted;
    *out_accepted  = tot_accepted;
    return true;
}

static void report_bf16_cache(hy41_worker *w, hy41_worker_info &snapshot, const char *mode)
{
    if (snapshot.variant != HY41_VARIANT_BF16_NATIVE) return;
    hy41_worker_info now;
    hy41_worker_get_info(w, &now);
    hy41_worker_info wend = now;
    wend.expert_cache_hits -= snapshot.expert_cache_hits;
    wend.expert_cache_misses -= snapshot.expert_cache_misses;
    wend.expert_io_ms -= snapshot.expert_io_ms;
    wend.expert_admitted_copies -= snapshot.expert_admitted_copies;
    wend.expert_stage_wait_ms -= snapshot.expert_stage_wait_ms;
    wend.expert_prefill_hits -= snapshot.expert_prefill_hits;
    wend.expert_prefill_misses -= snapshot.expert_prefill_misses;
    wend.expert_prefill_io_ms -= snapshot.expert_prefill_io_ms;
    wend.expert_decode_hits -= snapshot.expert_decode_hits;
    wend.expert_decode_misses -= snapshot.expert_decode_misses;
    wend.expert_decode_io_ms -= snapshot.expert_decode_io_ms;
    snapshot = now;
    if ((wend.expert_cache_hits + wend.expert_cache_misses) > 0u) {
        const uint64_t tot = wend.expert_cache_hits + wend.expert_cache_misses;
        const uint64_t ptot = wend.expert_prefill_hits + wend.expert_prefill_misses;
        const uint64_t dtot = wend.expert_decode_hits + wend.expert_decode_misses;
        fprintf(stderr,
                "[hy41 BF16 cache%s] slots=%u/512 total=%" PRIu64 "/%" PRIu64 " (%.1f%% hit, io=%.1f ms, admit=%" PRIu64 ", wait=%.1f ms)"
                " | prefill=%" PRIu64 "/%" PRIu64 " (%.1f%%, io=%.1f ms) | decode=%" PRIu64 "/%" PRIu64 " (%.1f%%, io=%.1f ms)\n",
                mode, wend.expert_cache_slots_per_layer, wend.expert_cache_hits, tot,
                100.0 * static_cast<double>(wend.expert_cache_hits) / static_cast<double>(tot),
                wend.expert_io_ms, wend.expert_admitted_copies, wend.expert_stage_wait_ms,
                wend.expert_prefill_hits, ptot,
                ptot ? (100.0 * static_cast<double>(wend.expert_prefill_hits) / static_cast<double>(ptot)) : 0.0,
                wend.expert_prefill_io_ms,
                wend.expert_decode_hits, dtot,
                dtot ? (100.0 * static_cast<double>(wend.expert_decode_hits) / static_cast<double>(dtot)) : 0.0,
                wend.expert_decode_io_ms);
    }
}

int main(int argc, char **argv)
{
    hy41_worker_config cfg;
    hy41_worker_config_init(&cfg);
    cfg.verbose = true;

    bool synthetic        = false;
    bool no_think         = false;
    bool verify_dfly      = false;
    bool vision_on_demand = false;
    uint32_t dfly_k       = 7u;
    float dfly_conf       = 0.50f;
    const char *prompt_text = nullptr;
    const char *raw_prompt  = nullptr;
    const char *image_path  = nullptr;
    const char *tokens_csv  = nullptr;
    uint32_t n_gen = 32u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bundle") == 0 && i + 1 < argc)           cfg.bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)      cfg.engram_path_override = argv[++i];
        else if (strcmp(argv[i], "--synthetic") == 0)                   synthetic = true;
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)      prompt_text = argv[++i];
        else if (strcmp(argv[i], "--raw-prompt") == 0 && i + 1 < argc)  raw_prompt = argv[++i];
        else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc)       image_path = argv[++i];
        else if (strcmp(argv[i], "--vision-on-demand") == 0)            vision_on_demand = true;
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)      tokens_csv = argv[++i];
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc)     cfg.max_context = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc)       cfg.chunk_size = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--expert-cache-gib") == 0 && i + 1 < argc) cfg.expert_cache_gib = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--exact-attn") == 0)                  cfg.fast_prefill_attn = false;
        else if (strcmp(argv[i], "--fast-attn") == 0)                   cfg.fast_prefill_attn = true;
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc)         n_gen = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--no-think") == 0)                    no_think = true;
        else if (strcmp(argv[i], "--no-engram") == 0)                   cfg.disable_engram = true;
        else if (strcmp(argv[i], "--engram-bf16-eps") == 0)             cfg.engram_bf16_eps = true;
        else if (strcmp(argv[i], "--engram-buffered") == 0)             cfg.engram_direct_io = false;
        else if (strcmp(argv[i], "--no-dfly") == 0)                     cfg.disable_dfly = true;
        else if (strcmp(argv[i], "--dfly-k") == 0 && i + 1 < argc)      dfly_k = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--dfly-conf") == 0 && i + 1 < argc)   dfly_conf = static_cast<float>(atof(argv[++i]));
        else if (strcmp(argv[i], "--verify-dfly") == 0)                 verify_dfly = true;
        else if (strcmp(argv[i], "--quiet") == 0)                       cfg.verbose = false;
        else { print_usage(argv[0]); return 2; }
    }

    if (synthetic) {
        return run_synthetic_selftest(cfg.max_context > 4096u ? 2048u : cfg.max_context,
                                      cfg.chunk_size > 32u ? 32u : cfg.chunk_size,
                                      n_gen > 10u ? 10u : n_gen,
                                      cfg.fast_prefill_attn);
    }
    if (!cfg.bundle_dir) {
        print_usage(argv[0]);
        return 2;
    }

    char err[256];
    hy41_tokenizer *tok = nullptr;
    std::vector<uint32_t> prompt_ids;
    hy41_vision_output vout;
    memset(&vout, 0, sizeof vout);
    std::vector<int32_t> pos_xyz;
    bool has_mrope = false;
    int32_t mrope_delta = 0;

    if (image_path) {
        FILE *fp = fopen(image_path, "rb");
        if (!fp) {
            fprintf(stderr, "cannot open image '%s'\n", image_path);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        long fsz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        if (fsz <= 0 || fsz > 32L * 1024L * 1024L) {
            fclose(fp);
            fprintf(stderr, "invalid image file size %ld\n", fsz);
            return 1;
        }
        std::vector<uint8_t> raw_img(static_cast<size_t>(fsz));
        if (fread(raw_img.data(), 1u, raw_img.size(), fp) != raw_img.size()) {
            fclose(fp);
            fprintf(stderr, "failed reading image '%s'\n", image_path);
            return 1;
        }
        fclose(fp);

        char vis_path[1024];
        snprintf(vis_path, sizeof vis_path, "%s/vision.hy41", cfg.bundle_dir);
        hy41_vision *vis = nullptr;
        if (!hy41_vision_create(&vis, vis_path, vision_on_demand, err, sizeof err) ||
            !hy41_vision_encode_memory(vis, raw_img.data(), raw_img.size(), &vout, err, sizeof err)) {
            fprintf(stderr, "vision encode failed: %s\n", err);
            hy41_vision_destroy(vis);
            return 1;
        }
        hy41_vision_destroy(vis);
        fprintf(stderr, "[hy41] vision encoded %s -> %ux%u (grid %ux%u = %u tok) preproc=%.1fms vit=%.1fms\n",
                image_path, vout.resized_w, vout.resized_h, vout.grid_rows, vout.grid_cols,
                vout.n_tokens, vout.preproc_ms, vout.encode_ms);
    }

    if (tokens_csv) {
        if (!parse_csv_tokens(tokens_csv, prompt_ids)) {
            fprintf(stderr, "invalid --tokens CSV\n");
            hy41_vision_output_free(&vout);
            return 2;
        }
    } else {
        char tok_path[1024];
        snprintf(tok_path, sizeof tok_path, "%s/tokenizer.json", cfg.bundle_dir);
        if (!hy41_tokenizer_create_file(&tok, tok_path, err, sizeof err)) {
            fprintf(stderr, "tokenizer load failed: %s\n", err);
            hy41_vision_output_free(&vout);
            return 1;
        }
        ergo_token_buffer tb = { nullptr, 0u, 0u };
        if (raw_prompt) {
            if (!hy41_tokenizer_encode(tok, raw_prompt, strlen(raw_prompt), &tb, err, sizeof err)) {
                fprintf(stderr, "encode failed: %s\n", err);
                hy41_tokenizer_destroy(tok);
                hy41_vision_output_free(&vout);
                return 1;
            }
        } else {
            std::string msg_str = prompt_text ? prompt_text : (image_path ? "Describe what is in this image concisely." : "Explain what 2 + 2 equals in one sentence.");
            if (image_path) msg_str = std::string("@@HY41IMG_0:") + msg_str;
            ergo_chat_message m;
            memset(&m, 0, sizeof m);
            m.role = ERGO_ROLE_USER;
            m.content = msg_str.c_str();
            hy41_chat_options copts;
            hy41_chat_options_init(&copts);
            if (no_think) copts.reasoning_effort = "no_think";
            if (image_path) {
                copts.image_marker_prefix = "@@HY41IMG_";
                copts.image_token_counts  = &vout.n_tokens;
                copts.image_count         = 1u;
            }
            if (!hy41_chat_render_mm(tok, &m, 1u, &copts, &tb, nullptr, err, sizeof err)) {
                fprintf(stderr, "chat render failed: %s\n", err);
                hy41_tokenizer_destroy(tok);
                hy41_vision_output_free(&vout);
                return 1;
            }
        }
        prompt_ids.assign(tb.ids, tb.ids + tb.count);
        ergo_token_buffer_free(&tb);
        if (image_path) {
            pos_xyz.resize(prompt_ids.size() * 3u);
            if (!hy41_build_mrope_positions(prompt_ids.data(), prompt_ids.size(),
                                            &vout.grid_rows, &vout.grid_cols, 1u,
                                            pos_xyz.data(), &mrope_delta, err, sizeof err)) {
                fprintf(stderr, "mrope build failed: %s\n", err);
                hy41_tokenizer_destroy(tok);
                hy41_vision_output_free(&vout);
                return 1;
            }
            has_mrope = true;
        }
    }

    hy41_worker *w = nullptr;
    if (!hy41_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "hy41_worker_create failed: %s\n", err);
        hy41_tokenizer_destroy(tok);
        hy41_vision_output_free(&vout);
        return 1;
    }
    hy41_worker_info winfo;
    hy41_worker_get_info(w, &winfo);

    std::vector<uint32_t> generated;
    int rc = 0;

    const float *vis_ptr   = image_path ? vout.embd_f32 : nullptr;
    const uint32_t vis_cnt = image_path ? vout.n_tokens : 0u;
    const int32_t *xyz_ptr = has_mrope ? pos_xyz.data() : nullptr;

    if (verify_dfly) {
        if (!winfo.dfly_enabled) {
            fprintf(stderr, "--verify-dfly requires dfly.hy41 to be enabled\n");
            hy41_worker_destroy(w);
            hy41_tokenizer_destroy(tok);
            hy41_vision_output_free(&vout);
            return 1;
        }
        std::vector<uint32_t> base_ids;
        double pf_b = 0.0, dec_b = 0.0, io_b = 0.0;
        uint64_t rows_b = 0u;
        if (!run_base_decode(w, prompt_ids, vis_ptr, vis_cnt, xyz_ptr, has_mrope, mrope_delta,
                             n_gen, base_ids, &pf_b, &dec_b, &io_b, &rows_b, err, sizeof err)) {
            fprintf(stderr, "base decode failed: %s\n", err);
            hy41_worker_destroy(w);
            hy41_tokenizer_destroy(tok);
            hy41_vision_output_free(&vout);
            return 1;
        }
        const uint32_t b_steps = base_ids.size() > 1u ? static_cast<uint32_t>(base_ids.size() - 1u) : 0u;
        fprintf(stderr, "[hy41 BASE] prefill %zu tok in %.2f ms (%.2f tok/s) | decode %u tok in %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
                prompt_ids.size(), pf_b, 1000.0 * prompt_ids.size() / pf_b,
                b_steps, dec_b, b_steps ? 1000.0 * b_steps / dec_b : 0.0, b_steps ? dec_b / b_steps : 0.0);

        report_bf16_cache(w, winfo, " BASE");
        if (winfo.variant == HY41_VARIANT_BF16_NATIVE && winfo.expert_cache_slots_per_layer < HY41_ROUTED_EXPERTS) {
            fprintf(stderr, "[hy41] DFLY reuses the BASE expert cache. Run each mode separately for a cold comparison.\n");
        }
        double pf_d = 0.0, dec_d = 0.0, draft_d = 0.0, verify_d = 0.0, io_d = 0.0;
        uint32_t d_steps = 0u, d_drafted = 0u, d_accepted = 0u;
        if (!run_dfly_decode(w, prompt_ids, vis_ptr, vis_cnt, xyz_ptr, has_mrope, mrope_delta,
                             n_gen, dfly_k, dfly_conf, generated,
                             &pf_d, &dec_d, &draft_d, &verify_d, &io_d, &d_steps, &d_drafted, &d_accepted, err, sizeof err)) {
            fprintf(stderr, "dfly decode failed: %s\n", err);
            hy41_worker_destroy(w);
            hy41_tokenizer_destroy(tok);
            hy41_vision_output_free(&vout);
            return 1;
        }
        const uint32_t d_gen = generated.size() > 1u ? static_cast<uint32_t>(generated.size() - 1u) : 0u;
        const double d_tps = (d_gen && dec_d > 0.0) ? (1000.0 * d_gen / dec_d) : 0.0;
        const double b_tps = (b_steps && dec_b > 0.0) ? (1000.0 * b_steps / dec_b) : 0.0;
        fprintf(stderr,
                "[hy41 DFLY k=%u conf=%.2f] decode %u tok in %.2f ms (%.2f tok/s, %.2fx vs base) | "
                "steps=%u mean_emit=%.2f/step accept=%u/%u (%.1f%%) | draft=%.2fms/step verify=%.2fms/step io=%.2fms/step\n",
                dfly_k, dfly_conf, d_gen, dec_d, d_tps, b_tps > 0.0 ? d_tps / b_tps : 0.0,
                d_steps, d_steps ? static_cast<double>(d_gen) / d_steps : 0.0,
                d_accepted, d_drafted, d_drafted ? 100.0 * d_accepted / d_drafted : 0.0,
                d_steps ? draft_d / d_steps : 0.0, d_steps ? verify_d / d_steps : 0.0,
                d_steps ? io_d / d_steps : 0.0);

        const size_t n_cmp   = (base_ids.size() < generated.size()) ? base_ids.size() : generated.size();
        const size_t n_total = (base_ids.size() > generated.size()) ? base_ids.size() : generated.size();
        size_t matches = 0u;
        int first_diff = -1;
        for (size_t i = 0u; i < n_cmp; ++i) {
            if (base_ids[i] == generated[i]) matches++;
            else if (first_diff < 0) first_diff = static_cast<int>(i);
        }
        const bool len_match = (base_ids.size() == generated.size());
        const bool parity_ok = len_match && (matches == base_ids.size());
        printf("DFly2.1 greedy parity: %zu/%zu matched (base=%zu dfly=%zu, first_diff=%d) [%s]\n",
               matches, n_total, base_ids.size(), generated.size(), first_diff,
               parity_ok ? "PASS" : "FAIL");
        if (first_diff >= 0) {
            printf("  first diff at idx %d: base=%u dfly=%u\n", first_diff, base_ids[first_diff], generated[first_diff]);
        } else if (!len_match) {
            printf("  length mismatch at idx %zu: base_len=%zu dfly_len=%zu\n",
                   n_cmp, base_ids.size(), generated.size());
        }
        if (!parity_ok) rc = 1;
    } else if (winfo.dfly_enabled) {
        double pf_d = 0.0, dec_d = 0.0, draft_d = 0.0, verify_d = 0.0, io_d = 0.0;
        uint32_t d_steps = 0u, d_drafted = 0u, d_accepted = 0u;
        if (!run_dfly_decode(w, prompt_ids, vis_ptr, vis_cnt, xyz_ptr, has_mrope, mrope_delta,
                             n_gen, dfly_k, dfly_conf, generated,
                             &pf_d, &dec_d, &draft_d, &verify_d, &io_d, &d_steps, &d_drafted, &d_accepted, err, sizeof err)) {
            fprintf(stderr, "dfly decode failed: %s\n", err);
            hy41_worker_destroy(w);
            hy41_tokenizer_destroy(tok);
            hy41_vision_output_free(&vout);
            return 1;
        }
        const uint32_t d_gen = generated.size() > 1u ? static_cast<uint32_t>(generated.size() - 1u) : 0u;
        fprintf(stderr, "[hy41] prefill %zu tok in %.2f ms (%.2f tok/s)\n",
                prompt_ids.size(), pf_d, 1000.0 * prompt_ids.size() / pf_d);
        if (d_gen > 0u) {
            fprintf(stderr,
                    "[hy41 DFLY k=%u conf=%.2f] decode %u tok in %.2f ms (%.2f tok/s, %.2f ms/tok) | "
                    "steps=%u mean_emit=%.2f/step accept=%u/%u (%.1f%%) | draft=%.2fms verify=%.2fms io=%.2fms\n",
                    dfly_k, dfly_conf, d_gen, dec_d, 1000.0 * d_gen / dec_d, dec_d / d_gen,
                    d_steps, d_steps ? static_cast<double>(d_gen) / d_steps : 0.0,
                    d_accepted, d_drafted, d_drafted ? 100.0 * d_accepted / d_drafted : 0.0,
                    d_steps ? draft_d / d_steps : 0.0, d_steps ? verify_d / d_steps : 0.0,
                    d_steps ? io_d / d_steps : 0.0);
        }
    } else {
        double pf_b = 0.0, dec_b = 0.0, io_b = 0.0;
        uint64_t rows_b = 0u;
        if (!run_base_decode(w, prompt_ids, vis_ptr, vis_cnt, xyz_ptr, has_mrope, mrope_delta,
                             n_gen, generated, &pf_b, &dec_b, &io_b, &rows_b, err, sizeof err)) {
            fprintf(stderr, "base decode failed: %s\n", err);
            hy41_worker_destroy(w);
            hy41_tokenizer_destroy(tok);
            hy41_vision_output_free(&vout);
            return 1;
        }
        fprintf(stderr, "[hy41] prefill %zu tok in %.2f ms (%.2f tok/s)\n",
                prompt_ids.size(), pf_b, 1000.0 * prompt_ids.size() / pf_b);
        const uint32_t dec_steps = generated.size() > 1u ? static_cast<uint32_t>(generated.size() - 1u) : 0u;
        if (dec_steps > 0u) {
            fprintf(stderr, "[hy41] decode %u tok in %.2f ms (%.2f tok/s, %.2f ms/tok, engram_io=%.2f ms/tok, rows=%" PRIu64 ")\n",
                    dec_steps, dec_b, 1000.0 * dec_steps / dec_b,
                    dec_b / dec_steps, io_b / dec_steps, rows_b);
        }
    }

    report_bf16_cache(w, winfo, verify_dfly ? " DFLY (warm)" : "");

    printf("Generated IDs (%zu):", generated.size());
    for (uint32_t id : generated) printf(" %u", id);
    printf("\n");
    if (tok) {
        char *text = nullptr;
        if (hy41_tokenizer_decode(tok, generated.data(), generated.size(), false, &text, nullptr)) {
            printf("--- Output ---\n%s\n", text);
            free(text);
        }
    }

    hy41_worker_destroy(w);
    hy41_tokenizer_destroy(tok);
    hy41_vision_output_free(&vout);
    return rc;
}

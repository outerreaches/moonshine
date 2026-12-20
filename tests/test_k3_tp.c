#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "k3_tp.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        exit(1); \
    } \
} while (0)

typedef struct {
    k3_tp_conn     *srv;
    k3_tp_handshake local;
    bool            expect_hs_ok;
    size_t          exchange_bytes;
    bool            use_dual;
    bool            ok;
    char            err[256];
} ServerArgs;

static void *server_thread(void *arg)
{
    ServerArgs *sa = (ServerArgs *)arg;
    sa->ok = false;
    if (!k3_tp_accept(sa->srv, sa->err, sizeof(sa->err))) return NULL;
    k3_tp_handshake peer;
    bool hs_ok = k3_tp_do_handshake(sa->srv, &sa->local, &peer, sa->err, sizeof(sa->err));
    if (hs_ok != sa->expect_hs_ok) {
        snprintf(sa->err, sizeof(sa->err), "unexpected hs_ok=%d", (int)hs_ok);
        return NULL;
    }
    if (!hs_ok) {
        sa->ok = true;
        return NULL;
    }
    if (sa->exchange_bytes > 0u) {
        uint8_t *sbuf = (uint8_t *)malloc(sa->exchange_bytes);
        uint8_t *rbuf = (uint8_t *)malloc(sa->exchange_bytes);
        for (size_t i = 0; i < sa->exchange_bytes; ++i) sbuf[i] = (uint8_t)((i * 7u + 3u) & 0xffu);
        if (!k3_tp_exchange(sa->srv, sbuf, rbuf, sa->exchange_bytes, sa->use_dual,
                            sa->err, sizeof(sa->err))) {
            free(sbuf);
            free(rbuf);
            return NULL;
        }
        for (size_t i = 0; i < sa->exchange_bytes; ++i) {
            if (rbuf[i] != (uint8_t)((i * 13u + 5u) & 0xffu)) {
                snprintf(sa->err, sizeof(sa->err), "server recv mismatch at %zu", i);
                free(sbuf);
                free(rbuf);
                return NULL;
            }
        }
        free(sbuf);
        free(rbuf);
    }
    sa->ok = true;
    return NULL;
}

static k3_tp_handshake make_hs(uint32_t role, uint32_t has_link1)
{
    k3_tp_handshake h;
    memset(&h, 0, sizeof(h));
    h.magic = K3_TP_MAGIC;
    h.version = K3_TP_VERSION;
    h.role = role;
    h.moe_layers = 92u;
    h.experts_per_layer = 384u;
    h.top_k = 16u;
    h.latent_dim = 2048u;
    h.expert_hidden = 5120u;
    h.expert_bytes = 17547264u;
    h.r1_total_slots = role == 1u ? 5120u : 0u;
    h.has_link1 = has_link1;
    h.r1_has_mzg2 = role == 1u ? 1u : 0u;
    h.max_prefill_tokens = 8192u;
    h.max_prefill_rows = 16384u;
    h.capabilities =
        K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT;
    h.model_layout_crc64 = UINT64_C(0x123456789abcdef0);
    return h;
}

int main(void)
{
    char host[64];
    uint16_t port = 0u;
    CHECK(k3_tp_parse_endpoint("10.10.1.2:51820", 9999u, host, sizeof(host), &port),
          "parse host:port");
    CHECK(strcmp(host, "10.10.1.2") == 0 && port == 51820u, "parsed values");
    CHECK(k3_tp_parse_endpoint("10.10.1.2", 51821u, host, sizeof(host), &port),
          "parse host default port");
    CHECK(strcmp(host, "10.10.1.2") == 0 && port == 51821u, "parsed default port");

    k3_tp_conn srv, cli;
    k3_tp_conn_init(&srv);
    k3_tp_conn_init(&cli);
    uint16_t p0 = 0u, p1 = 0u;
    char err[256] = {0};
    CHECK(k3_tp_listen(&srv, "127.0.0.1", 0u, "127.0.0.1", 0u, &p0, &p1, err, sizeof(err)),
          err);
    CHECK(p0 > 0u && p1 > 0u, "ephemeral dual ports");

    /* 1. Dual-link handshake + 256 KiB full-duplex striped exchange */
    ServerArgs sa;
    memset(&sa, 0, sizeof(sa));
    sa.srv = &srv;
    sa.local = make_hs(1u, 1u);
    sa.expect_hs_ok = true;
    sa.exchange_bytes = 256u * 1024u;
    sa.use_dual = true;
    pthread_t th;
    CHECK(pthread_create(&th, NULL, server_thread, &sa) == 0, "spawn server");
    CHECK(k3_tp_connect(&cli, "127.0.0.1", p0, "127.0.0.1", p1, 5000u, err, sizeof(err)),
          err);
    k3_tp_handshake c_hs = make_hs(0u, 1u);
    k3_tp_handshake peer_hs;
    CHECK(k3_tp_do_handshake(&cli, &c_hs, &peer_hs, err, sizeof(err)), err);
    CHECK(peer_hs.r1_total_slots == 5120u && peer_hs.r1_has_mzg2 == 1u &&
          peer_hs.max_prefill_tokens == 8192u && peer_hs.max_prefill_rows == 16384u &&
          (peer_hs.capabilities & (K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT)) ==
              (K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT),
          "peer handshake fields");

    uint8_t *sbuf = (uint8_t *)malloc(sa.exchange_bytes);
    uint8_t *rbuf = (uint8_t *)malloc(sa.exchange_bytes);
    for (size_t i = 0; i < sa.exchange_bytes; ++i) sbuf[i] = (uint8_t)((i * 13u + 5u) & 0xffu);
    CHECK(k3_tp_exchange(&cli, sbuf, rbuf, sa.exchange_bytes, true, err, sizeof(err)), err);
    for (size_t i = 0; i < sa.exchange_bytes; ++i) {
        CHECK(rbuf[i] == (uint8_t)((i * 7u + 3u) & 0xffu), "client dual exchange byte match");
    }
    free(sbuf);
    free(rbuf);
    pthread_join(th, NULL);
    CHECK(sa.ok, sa.err);
    k3_tp_conn_close(&cli);

    /* 2. Mismatched experts_per_layer must fail closed */
    memset(&sa, 0, sizeof(sa));
    sa.srv = &srv;
    sa.local = make_hs(1u, 1u);
    sa.expect_hs_ok = false;
    CHECK(pthread_create(&th, NULL, server_thread, &sa) == 0, "spawn mismatch server");
    CHECK(k3_tp_connect(&cli, "127.0.0.1", p0, "127.0.0.1", p1, 5000u, err, sizeof(err)),
          err);
    c_hs = make_hs(0u, 1u);
    c_hs.experts_per_layer = 896u;
    CHECK(!k3_tp_do_handshake(&cli, &c_hs, &peer_hs, err, sizeof(err)),
          "mismatch rejected");
    pthread_join(th, NULL);
    CHECK(sa.ok, sa.err);
    k3_tp_conn_close(&cli);

    /* 3. Old protocol version (v1 vs v2) must fail closed at handshake */
    memset(&sa, 0, sizeof(sa));
    sa.srv = &srv;
    sa.local = make_hs(1u, 1u);
    sa.expect_hs_ok = false;
    CHECK(pthread_create(&th, NULL, server_thread, &sa) == 0, "spawn v1 mismatch server");
    CHECK(k3_tp_connect(&cli, "127.0.0.1", p0, "127.0.0.1", p1, 5000u, err, sizeof(err)),
          err);
    c_hs = make_hs(0u, 1u);
    c_hs.version = 1u;
    CHECK(!k3_tp_do_handshake(&cli, &c_hs, &peer_hs, err, sizeof(err)),
          "v1 version rejected");
    pthread_join(th, NULL);
    CHECK(sa.ok, sa.err);
    k3_tp_conn_close(&cli);

    /* 4. Missing wave/latent-reuse capabilities must fail closed at handshake */
    memset(&sa, 0, sizeof(sa));
    sa.srv = &srv;
    sa.local = make_hs(1u, 1u);
    sa.expect_hs_ok = false;
    CHECK(pthread_create(&th, NULL, server_thread, &sa) == 0, "spawn cap mismatch server");
    CHECK(k3_tp_connect(&cli, "127.0.0.1", p0, "127.0.0.1", p1, 5000u, err, sizeof(err)),
          err);
    c_hs = make_hs(0u, 1u);
    c_hs.capabilities = K3_TP_CAP_PREFILL_WAVES; /* missing REUSE_LATENT */
    CHECK(!k3_tp_do_handshake(&cli, &c_hs, &peer_hs, err, sizeof(err)),
          "missing capability rejected");
    pthread_join(th, NULL);
    CHECK(sa.ok, sa.err);

    /* 5. Synthetic wave-partitioner boundary check (16,383 / 16,384 / 16,385 rows)
     *    and follower MXFP4 expert-batch split invariant (1..8,192 rows). */
    {
        const uint32_t max_wave_rows = 16384u;
        const uint32_t totals[3] = { 16383u, 16384u, 16385u };
        const uint32_t expected_waves[3] = { 1u, 1u, 2u };
        for (int tc = 0; tc < 3; ++tc) {
            uint32_t counts[256];
            uint32_t n = 0u;
            uint32_t rem = totals[tc];
            while (rem > 0u) {
                uint32_t take = rem > 500u ? 500u : rem;
                counts[n++] = take;
                rem -= take;
            }
            uint32_t waves = 0u;
            uint32_t ti = 0u;
            uint32_t summed = 0u;
            while (ti < n) {
                waves++;
                uint32_t wrows = 0u;
                while (ti < n) {
                    if (wrows > 0u && wrows + counts[ti] > max_wave_rows) break;
                    wrows += counts[ti++];
                }
                CHECK(wrows > 0u && wrows <= max_wave_rows, "wave row bound");
                summed += wrows;
            }
            CHECK(waves == expected_waves[tc], "wave count at 16383/16384/16385");
            CHECK(summed == totals[tc], "wave partition preserves total rows");
        }
        /* Follower kMaxExpertBatch=1024 tail-avoidance split check for every size 1..8192 */
        for (uint32_t total = 1u; total <= 8192u; ++total) {
            uint32_t off = 0u;
            uint32_t slices = 0u;
            while (off < total) {
                uint32_t rem = total - off;
                uint32_t cur = rem;
                if (rem > 1024u) {
                    cur = (rem - 1024u <= 32u) ? (1024u - 64u) : 1024u;
                }
                CHECK(cur > 0u && cur <= 1024u, "slice bound");
                if (total > 1024u) {
                    CHECK(cur > 32u, "no small-M <=32 tail split");
                }
                off += cur;
                slices++;
            }
            CHECK(off == total && slices > 0u, "split sum exact");
        }
    }

    /* 6. Optional K3_TP_CAP_R1_PREFETCH / K3_TP_CAP_STATS capability bits & structs. */
    {
        k3_tp_msg_hdr ph;
        memset(&ph, 0, sizeof(ph));
        ph.cmd = K3_TP_CMD_MOE_PREFETCH;
        ph.flags = 2u;
        ph.arg0 = 42u;
        const uint16_t e0 = 123u, e1 = 895u;
        ph.arg1 = (uint32_t)e0 | ((uint32_t)e1 << 16u);
        CHECK(sizeof(ph) == 24u, "MOE_PREFETCH header is 24 bytes");
        CHECK((ph.arg1 & 0xffffu) == e0 && ((ph.arg1 >> 16u) & 0xffffu) == e1,
              "MOE_PREFETCH expert IDs pack/unpack cleanly");
        CHECK((K3_TP_CAP_R1_PREFETCH & (K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT)) == 0u,
              "R1_PREFETCH capability bit is disjoint");
        CHECK((K3_TP_CAP_STATS & (K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT |
                                  K3_TP_CAP_R1_PREFETCH)) == 0u,
              "STATS capability bit is disjoint");
        CHECK(sizeof(k3_tp_follower_stats) == 128u, "k3_tp_follower_stats is fixed 128 bytes");
        CHECK(K3_TP_ACK_OK == 1u, "K3_TP_ACK_OK is 1");
    }

    k3_tp_conn_close(&cli);
    k3_tp_conn_close(&srv);
    printf("K3 dual-link TP transport: PASS\n");
    return 0;
}

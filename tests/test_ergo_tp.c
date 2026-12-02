#include "ergo_tp.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    ergo_tp_conn      conn;
    ergo_tp_handshake hs;
    bool              expect_fail;
    bool              ok;
    char              error[256];
} ServerCtx;

static ergo_tp_handshake make_hs(uint32_t role, uint32_t r1_slots, uint32_t has_link1)
{
    ergo_tp_handshake h;
    memset(&h, 0, sizeof(h));
    h.magic = ERGO_TP_MAGIC;
    h.version = ERGO_TP_VERSION;
    h.role = role;
    h.active_layers = 64u;
    h.chunk_tokens = 512u;
    h.max_context = 65536u;
    h.q_heads_r0 = 32u; h.q_heads_r1 = 32u;
    h.kv_heads_r0 = 4u; h.kv_heads_r1 = 4u;
    h.shared_inter_r0 = 4096u; h.shared_inter_r1 = 4096u;
    h.dense_inter_r0 = 16384u; h.dense_inter_r1 = 16384u;
    h.vocab_r0 = 131072u; h.vocab_r1 = 131072u;
    h.static_q8 = 1u;
    h.wire_bf16 = 0u;
    h.r1_total_slots = r1_slots;
    h.has_link1 = has_link1;
    for (int i = 0; i < 32; ++i) h.model_sha256[i] = (uint8_t)(0xA0 + i);
    return h;
}

static void *server_thread(void *arg)
{
    ServerCtx *ctx = (ServerCtx *)arg;
    ctx->ok = false;
    if (!ergo_tp_accept(&ctx->conn, ctx->error, sizeof(ctx->error))) return NULL;

    ergo_tp_handshake peer;
    bool hs_ok = ergo_tp_do_handshake(&ctx->conn, &ctx->hs, &peer, ctx->error, sizeof(ctx->error));
    if (ctx->expect_fail) {
        ctx->ok = !hs_ok;
        return NULL;
    }
    if (!hs_ok) return NULL;

    /* Test 16 KiB single-link, 128 KiB dual-link, and 4 MiB dual-link full-duplex exchanges */
    const size_t sizes[3] = { 16384u, 131072u, 4u * 1024u * 1024u };
    for (int i = 0; i < 3; ++i) {
        size_t n = sizes[i];
        uint8_t *sbuf = (uint8_t *)malloc(n);
        uint8_t *rbuf = (uint8_t *)malloc(n);
        for (size_t j = 0; j < n; ++j) sbuf[j] = (uint8_t)((j * 7u + 0x5Au + (size_t)i) & 0xFFu);
        bool ok = ergo_tp_exchange(&ctx->conn, sbuf, rbuf, n, i > 0, ctx->error, sizeof(ctx->error));
        if (ok) {
            for (size_t j = 0; j < n; ++j) {
                uint8_t exp = (uint8_t)((j * 3u + 0x11u + (size_t)i) & 0xFFu);
                if (rbuf[j] != exp) {
                    snprintf(ctx->error, sizeof(ctx->error), "server mismatch size=%zu at %zu", n, j);
                    ok = false;
                    break;
                }
            }
        }
        free(sbuf);
        free(rbuf);
        if (!ok) return NULL;
    }

    /* Test link1 fill command + ack */
    ergo_tp_fill_hdr fhdr;
    if (!ergo_tp_recv_all(ctx->conn.fd1, &fhdr, sizeof(fhdr), ctx->error, sizeof(ctx->error))) return NULL;
    if (fhdr.cmd != ERGO_TP_FILL_RAW || fhdr.sparky_slot != 42u || fhdr.payload_bytes != 65536u) {
        snprintf(ctx->error, sizeof(ctx->error), "bad fill hdr");
        return NULL;
    }
    uint8_t *fbuf = (uint8_t *)malloc((size_t)fhdr.payload_bytes);
    if (!ergo_tp_recv_all(ctx->conn.fd1, fbuf, (size_t)fhdr.payload_bytes, ctx->error, sizeof(ctx->error))) {
        free(fbuf);
        return NULL;
    }
    bool match = true;
    for (size_t j = 0; j < (size_t)fhdr.payload_bytes; ++j) {
        if (fbuf[j] != (uint8_t)(j ^ 0xCCu)) { match = false; break; }
    }
    free(fbuf);
    if (!match) {
        snprintf(ctx->error, sizeof(ctx->error), "fill payload mismatch");
        return NULL;
    }
    ergo_tp_fill_ack ack = { fhdr.seq, fhdr.sparky_slot, 0u };
    if (!ergo_tp_send_all(ctx->conn.fd1, &ack, sizeof(ack), ctx->error, sizeof(ctx->error))) return NULL;

    /* Test RPC shutdown command on link0 */
    ergo_tp_msg_hdr cmd;
    if (!ergo_tp_recv_all(ctx->conn.fd0, &cmd, sizeof(cmd), ctx->error, sizeof(ctx->error))) return NULL;
    if (cmd.cmd != ERGO_TP_CMD_SHUTDOWN) {
        snprintf(ctx->error, sizeof(ctx->error), "expected SHUTDOWN got %u", cmd.cmd);
        return NULL;
    }
    ctx->ok = true;
    return NULL;
}

int main(void)
{
    char err[256];
    char host[64];
    uint16_t port = 0u;
    if (!ergo_tp_parse_endpoint("10.42.0.9:51810", 51810u, host, sizeof(host), &port) ||
        strcmp(host, "10.42.0.9") != 0 || port != 51810u) {
        fprintf(stderr, "parse_endpoint failed (explicit port)\n");
        return 1;
    }
    if (!ergo_tp_parse_endpoint("10.42.0.2", 51811u, host, sizeof(host), &port) ||
        strcmp(host, "10.42.0.2") != 0 || port != 51811u) {
        fprintf(stderr, "parse_endpoint failed (default port)\n");
        return 1;
    }

    /* 1. Happy-path dual-link loopback test */
    ServerCtx sctx;
    memset(&sctx, 0, sizeof(sctx));
    ergo_tp_conn_init(&sctx.conn);
    sctx.hs = make_hs(1u, 2898u, 1u);
    sctx.expect_fail = false;

    uint16_t p0 = 0u, p1 = 0u;
    if (!ergo_tp_listen(&sctx.conn, "127.0.0.1", 0u, "127.0.0.1", 0u, &p0, &p1, err, sizeof(err))) {
        fprintf(stderr, "listen failed: %s\n", err);
        return 1;
    }
    pthread_t th;
    pthread_create(&th, NULL, server_thread, &sctx);

    ergo_tp_conn cconn;
    ergo_tp_conn_init(&cconn);
    if (!ergo_tp_connect(&cconn, "127.0.0.1", p0, "127.0.0.1", p1, 5000u, err, sizeof(err))) {
        fprintf(stderr, "connect failed: %s\n", err);
        return 1;
    }
    ergo_tp_handshake chs = make_hs(0u, 0u, 1u);
    ergo_tp_handshake peer;
    if (!ergo_tp_do_handshake(&cconn, &chs, &peer, err, sizeof(err))) {
        fprintf(stderr, "handshake failed: %s\n", err);
        return 1;
    }
    if (peer.r1_total_slots != 2898u) {
        fprintf(stderr, "r1_total_slots mismatch: %u\n", peer.r1_total_slots);
        return 1;
    }

    const size_t sizes[3] = { 16384u, 131072u, 4u * 1024u * 1024u };
    for (int i = 0; i < 3; ++i) {
        size_t n = sizes[i];
        uint8_t *sbuf = (uint8_t *)malloc(n);
        uint8_t *rbuf = (uint8_t *)malloc(n);
        for (size_t j = 0; j < n; ++j) sbuf[j] = (uint8_t)((j * 3u + 0x11u + (size_t)i) & 0xFFu);
        if (!ergo_tp_exchange(&cconn, sbuf, rbuf, n, i > 0, err, sizeof(err))) {
            fprintf(stderr, "client exchange %zu failed: %s\n", n, err);
            return 1;
        }
        for (size_t j = 0; j < n; ++j) {
            uint8_t exp = (uint8_t)((j * 7u + 0x5Au + (size_t)i) & 0xFFu);
            if (rbuf[j] != exp) {
                fprintf(stderr, "client mismatch size=%zu at %zu\n", n, j);
                return 1;
            }
        }
        free(sbuf);
        free(rbuf);
    }

    /* Send fill packet on link1 and verify non-blocking + blocking ack */
    ergo_tp_fill_hdr fhdr = { ERGO_TP_FILL_RAW, 42u, 5u, 19u, 777u, 65536u };
    uint8_t *fbuf = (uint8_t *)malloc(65536u);
    for (size_t j = 0; j < 65536u; ++j) fbuf[j] = (uint8_t)(j ^ 0xCCu);
    if (!ergo_tp_send_all(cconn.fd1, &fhdr, sizeof(fhdr), err, sizeof(err)) ||
        !ergo_tp_send_all(cconn.fd1, fbuf, 65536u, err, sizeof(err))) {
        fprintf(stderr, "fill send failed: %s\n", err);
        return 1;
    }
    free(fbuf);
    ergo_tp_fill_ack ack;
    if (!ergo_tp_recv_all(cconn.fd1, &ack, sizeof(ack), err, sizeof(err)) ||
        ack.seq != 777u || ack.sparky_slot != 42u || ack.status != 0u) {
        fprintf(stderr, "fill ack mismatch\n");
        return 1;
    }

    ergo_tp_msg_hdr bye = { ERGO_TP_CMD_SHUTDOWN, 0u, 0u, 0u, 0u };
    if (!ergo_tp_send_all(cconn.fd0, &bye, sizeof(bye), err, sizeof(err))) {
        fprintf(stderr, "shutdown send failed: %s\n", err);
        return 1;
    }

    pthread_join(th, NULL);
    ergo_tp_conn_close(&cconn);
    if (!sctx.ok) {
        fprintf(stderr, "server failed: %s\n", sctx.error);
        return 1;
    }

    /* 2. Fail-closed handshake mismatch test (wrong SHA-256) */
    sctx.expect_fail = true;
    sctx.ok = false;
    pthread_create(&th, NULL, server_thread, &sctx);
    if (!ergo_tp_connect(&cconn, "127.0.0.1", p0, "127.0.0.1", p1, 5000u, err, sizeof(err))) {
        fprintf(stderr, "reconnect failed: %s\n", err);
        return 1;
    }
    chs.model_sha256[0] ^= 0xFFu;
    if (ergo_tp_do_handshake(&cconn, &chs, &peer, err, sizeof(err))) {
        fprintf(stderr, "expected handshake mismatch to fail\n");
        return 1;
    }
    pthread_join(th, NULL);
    ergo_tp_conn_close(&cconn);
    ergo_tp_conn_close(&sctx.conn);
    if (!sctx.ok) {
        fprintf(stderr, "server did not reject mismatched handshake\n");
        return 1;
    }

    printf("test_ergo_tp: PASS (dual-link 16K/128K/4M exchange, link1 fill+ack, fail-closed handshake)\n");
    return 0;
}

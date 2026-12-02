#include "ergo_tp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage:\n"
            "  Server: %s --server --bind0 IP:PORT [--bind1 IP:PORT]\n"
            "  Client: %s --client --peer0 IP:PORT [--peer1 IP:PORT]\n",
            prog, prog);
}

int main(int argc, char **argv)
{
    bool is_server = false, is_client = false;
    const char *ep0 = NULL, *ep1 = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--server") == 0) is_server = true;
        else if (strcmp(argv[i], "--client") == 0) is_client = true;
        else if ((strcmp(argv[i], "--bind0") == 0 || strcmp(argv[i], "--peer0") == 0) && i + 1 < argc) ep0 = argv[++i];
        else if ((strcmp(argv[i], "--bind1") == 0 || strcmp(argv[i], "--peer1") == 0) && i + 1 < argc) ep1 = argv[++i];
        else { usage(argv[0]); return 1; }
    }
    if ((is_server == is_client) || !ep0) { usage(argv[0]); return 1; }

    char h0[64], h1[64];
    uint16_t p0 = 0u, p1 = 0u;
    if (!ergo_tp_parse_endpoint(ep0, ERGO_TP_DEFAULT_PORT0, h0, sizeof(h0), &p0)) {
        fprintf(stderr, "bad endpoint0: %s\n", ep0);
        return 1;
    }
    if (ep1 && !ergo_tp_parse_endpoint(ep1, ERGO_TP_DEFAULT_PORT1, h1, sizeof(h1), &p1)) {
        fprintf(stderr, "bad endpoint1: %s\n", ep1);
        return 1;
    }

    char err[256];
    ergo_tp_conn conn;
    ergo_tp_conn_init(&conn);

    if (is_server) {
        if (!ergo_tp_listen(&conn, h0, p0, ep1 ? h1 : NULL, ep1 ? p1 : 0u, NULL, NULL, err, sizeof(err))) {
            fprintf(stderr, "listen: %s\n", err);
            return 1;
        }
        printf("ergo_tp_probe server listening on %s:%u%s%s\n",
               h0, (unsigned)p0, ep1 ? " + " : "", ep1 ? ep1 : "");
        fflush(stdout);
        if (!ergo_tp_accept(&conn, err, sizeof(err))) {
            fprintf(stderr, "accept: %s\n", err);
            return 1;
        }
        size_t max_bytes = 36u * 1024u * 1024u;
        uint8_t *sbuf = (uint8_t *)malloc(max_bytes);
        uint8_t *rbuf = (uint8_t *)malloc(max_bytes);
        memset(sbuf, 0x5A, max_bytes);

        for (;;) {
            ergo_tp_msg_hdr hdr;
            if (!ergo_tp_recv_all(conn.fd0, &hdr, sizeof(hdr), err, sizeof(err))) break;
            if (hdr.cmd == ERGO_TP_CMD_SHUTDOWN) break;
            if (hdr.cmd == ERGO_TP_CMD_PING) {
                size_t bytes = (size_t)hdr.arg0;
                uint32_t iters = hdr.arg1;
                uint32_t mode = hdr.flags; /* 0=link0 exch, 1=dual exch, 2=link1 one-way recv+ack */
                for (uint32_t it = 0; it < iters; ++it) {
                    if (mode == 2u) {
                        if (!ergo_tp_recv_all(conn.fd1, rbuf, bytes, err, sizeof(err))) goto done;
                        ergo_tp_fill_ack ack = { it, 0u, 0u };
                        if (!ergo_tp_send_all(conn.fd1, &ack, sizeof(ack), err, sizeof(err))) goto done;
                    } else {
                        if (!ergo_tp_exchange(&conn, sbuf, rbuf, bytes, mode == 1u, err, sizeof(err))) goto done;
                    }
                }
            }
        }
    done:
        free(sbuf);
        free(rbuf);
        ergo_tp_conn_close(&conn);
        return 0;
    }

    if (!ergo_tp_connect(&conn, h0, p0, ep1 ? h1 : NULL, ep1 ? p1 : 0u, 10000u, err, sizeof(err))) {
        fprintf(stderr, "connect: %s\n", err);
        return 1;
    }
    printf("ergo_tp_probe connected to %s:%u%s%s\n",
           h0, (unsigned)p0, ep1 ? " + " : "", ep1 ? ep1 : "");

    const struct {
        const char *label;
        size_t      bytes;
        uint32_t    iters;
        uint32_t    mode; /* 0=link0 bidi, 1=dual bidi, 2=link1 uni+ack */
    } cases[] = {
        { "16 KiB bidi (link0, BF16 wo/hidden)",   16384u,              500u, 0u },
        { "32 KiB bidi (link0, F32 wo/hidden)",    32768u,              500u, 0u },
        { "64 KiB bidi (link0, MoE decode)",       65536u,              300u, 0u },
        { "512 KiB bidi (link0, lm_head logits)",  524288u,             100u, 0u },
        { "8 MiB bidi (link0 only, prefill)",      8u * 1024u * 1024u,   30u, 0u },
        { "8 MiB bidi (DUAL striped, prefill)",    8u * 1024u * 1024u,   30u, 1u },
        { "29 MiB uni (link1 MZG2 fill + ack)",    29u * 1024u * 1024u,  20u, 2u },
        { "34 MiB uni (link1 RAW MXFP4 + ack)",    34u * 1024u * 1024u,  20u, 2u },
    };

    size_t max_bytes = 36u * 1024u * 1024u;
    uint8_t *sbuf = (uint8_t *)malloc(max_bytes);
    uint8_t *rbuf = (uint8_t *)malloc(max_bytes);
    memset(sbuf, 0xA5, max_bytes);

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        if ((cases[c].mode == 1u || cases[c].mode == 2u) && conn.fd1 < 0) continue;
        ergo_tp_msg_hdr hdr = { ERGO_TP_CMD_PING, cases[c].mode, cases[c].bytes, cases[c].iters, 0u };
        if (!ergo_tp_send_all(conn.fd0, &hdr, sizeof(hdr), err, sizeof(err))) {
            fprintf(stderr, "send hdr: %s\n", err);
            return 1;
        }
        double *times = (double *)malloc(cases[c].iters * sizeof(double));
        for (uint32_t it = 0; it < cases[c].iters; ++it) {
            double t0 = now_sec();
            if (cases[c].mode == 2u) {
                if (!ergo_tp_send_all(conn.fd1, sbuf, cases[c].bytes, err, sizeof(err))) {
                    fprintf(stderr, "link1 send: %s\n", err);
                    return 1;
                }
                ergo_tp_fill_ack ack;
                if (!ergo_tp_recv_all(conn.fd1, &ack, sizeof(ack), err, sizeof(err))) {
                    fprintf(stderr, "link1 ack: %s\n", err);
                    return 1;
                }
            } else {
                if (!ergo_tp_exchange(&conn, sbuf, rbuf, cases[c].bytes, cases[c].mode == 1u, err, sizeof(err))) {
                    fprintf(stderr, "exchange: %s\n", err);
                    return 1;
                }
            }
            times[it] = now_sec() - t0;
        }
        qsort(times, cases[c].iters, sizeof(double), cmp_double);
        double p50 = times[cases[c].iters / 2u];
        double p95 = times[(cases[c].iters * 95u) / 100u];
        double gib_s = ((double)cases[c].bytes / (1024.0 * 1024.0 * 1024.0)) / p50;
        if (cases[c].mode != 2u) {
            printf("  %-38s p50=%7.1f us  p95=%7.1f us  per-dir=%.2f GiB/s (agg=%.2f GiB/s)\n",
                   cases[c].label, p50 * 1e6, p95 * 1e6, gib_s, gib_s * 2.0);
        } else {
            printf("  %-38s p50=%7.2f ms  p95=%7.2f ms  uni=%.2f GiB/s\n",
                   cases[c].label, p50 * 1e3, p95 * 1e3, gib_s);
        }
        free(times);
    }

    ergo_tp_msg_hdr bye = { ERGO_TP_CMD_SHUTDOWN, 0u, 0u, 0u, 0u };
    (void)ergo_tp_send_all(conn.fd0, &bye, sizeof(bye), err, sizeof(err));
    free(sbuf);
    free(rbuf);
    ergo_tp_conn_close(&conn);
    return 0;
}

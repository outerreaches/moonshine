#include "ergo_tp.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

static void tp_set_error(char *error, size_t size, const char *fmt, ...)
{
    if (!error || size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

void ergo_tp_conn_init(ergo_tp_conn *conn)
{
    if (!conn) return;
    conn->fd0 = -1;
    conn->fd1 = -1;
    conn->listen_fd0 = -1;
    conn->listen_fd1 = -1;
    conn->is_server = false;
}

void ergo_tp_disconnect_client(ergo_tp_conn *conn)
{
    if (!conn) return;
    if (conn->fd0 >= 0) { close(conn->fd0); conn->fd0 = -1; }
    if (conn->fd1 >= 0) { close(conn->fd1); conn->fd1 = -1; }
}

void ergo_tp_conn_close(ergo_tp_conn *conn)
{
    if (!conn) return;
    ergo_tp_disconnect_client(conn);
    if (conn->listen_fd0 >= 0) { close(conn->listen_fd0); conn->listen_fd0 = -1; }
    if (conn->listen_fd1 >= 0) { close(conn->listen_fd1); conn->listen_fd1 = -1; }
}

void ergo_tp_tune_socket(int fd)
{
    if (fd < 0) return;
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_BUSY_POLL
    int busy_us = 100;
    (void)setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof(busy_us));
#endif
    int buf_bytes = 32 * 1024 * 1024;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_bytes, sizeof(buf_bytes));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_bytes, sizeof(buf_bytes));
}

static bool set_nonblock(int fd, bool nb)
{
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    if (nb) flags |= O_NONBLOCK;
    else flags &= ~O_NONBLOCK;
    return fcntl(fd, F_SETFL, flags) == 0;
}

static int listen_one(const char *host,
                      uint16_t    port,
                      uint16_t   *out_port,
                      char       *error,
                      size_t      error_size)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        tp_set_error(error, error_size, "socket(): %s", strerror(errno));
        return -1;
    }
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    ergo_tp_tune_socket(fd);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (!host || host[0] == '\0' || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(fd);
        tp_set_error(error, error_size, "invalid bind IPv4 address '%s'", host);
        return -1;
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int e = errno;
        close(fd);
        tp_set_error(error, error_size, "bind(%s:%u): %s",
                     host ? host : "0.0.0.0", (unsigned)port, strerror(e));
        return -1;
    }
    if (listen(fd, 4) != 0) {
        int e = errno;
        close(fd);
        tp_set_error(error, error_size, "listen(%s:%u): %s",
                     host ? host : "0.0.0.0", (unsigned)port, strerror(e));
        return -1;
    }
    if (out_port) {
        socklen_t alen = sizeof(addr);
        if (getsockname(fd, (struct sockaddr *)&addr, &alen) == 0) {
            *out_port = ntohs(addr.sin_port);
        }
    }
    return fd;
}

bool ergo_tp_listen(ergo_tp_conn *conn,
                    const char   *host0,
                    uint16_t      port0,
                    const char   *host1,
                    uint16_t      port1,
                    uint16_t     *out_port0,
                    uint16_t     *out_port1,
                    char         *error,
                    size_t        error_size)
{
    if (!conn) {
        tp_set_error(error, error_size, "ergo_tp_listen: NULL conn");
        return false;
    }
    ergo_tp_conn_close(conn);
    conn->is_server = true;

    conn->listen_fd0 = listen_one(host0, port0, out_port0, error, error_size);
    if (conn->listen_fd0 < 0) return false;

    if (host1 != NULL || port1 > 0u) {
        conn->listen_fd1 = listen_one(host1, port1, out_port1, error, error_size);
        if (conn->listen_fd1 < 0) {
            ergo_tp_conn_close(conn);
            return false;
        }
    } else if (out_port1) {
        *out_port1 = 0u;
    }
    return true;
}

static int accept_one(int lfd, char *error, size_t error_size)
{
    for (;;) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd >= 0) {
            ergo_tp_tune_socket(cfd);
            return cfd;
        }
        if (errno == EINTR) continue;
        tp_set_error(error, error_size, "accept(): %s", strerror(errno));
        return -1;
    }
}

bool ergo_tp_accept(ergo_tp_conn *conn, char *error, size_t error_size)
{
    if (!conn || conn->listen_fd0 < 0) {
        tp_set_error(error, error_size, "ergo_tp_accept: not listening");
        return false;
    }
    ergo_tp_disconnect_client(conn);

    conn->fd0 = accept_one(conn->listen_fd0, error, error_size);
    if (conn->fd0 < 0) return false;

    if (conn->listen_fd1 >= 0) {
        conn->fd1 = accept_one(conn->listen_fd1, error, error_size);
        if (conn->fd1 < 0) {
            ergo_tp_disconnect_client(conn);
            return false;
        }
    }
    return true;
}

static int connect_one(const char *host,
                       uint16_t    port,
                       uint32_t    timeout_ms,
                       char       *error,
                       size_t      error_size)
{
    if (!host || host[0] == '\0' || port == 0u) {
        tp_set_error(error, error_size, "invalid peer endpoint");
        return -1;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        struct addrinfo hints, *res = NULL;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        int rc = getaddrinfo(host, NULL, &hints, &res);
        if (rc != 0 || !res) {
            tp_set_error(error, error_size, "resolve '%s': %s", host, gai_strerror(rc));
            return -1;
        }
        addr.sin_addr = ((struct sockaddr_in *)res->ai_addr)->sin_addr;
        freeaddrinfo(res);
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        tp_set_error(error, error_size, "socket(): %s", strerror(errno));
        return -1;
    }
    ergo_tp_tune_socket(fd);

    if (!set_nonblock(fd, true)) {
        close(fd);
        tp_set_error(error, error_size, "fcntl(O_NONBLOCK): %s", strerror(errno));
        return -1;
    }

    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    if (rc != 0 && errno != EINPROGRESS) {
        int e = errno;
        close(fd);
        tp_set_error(error, error_size, "connect(%s:%u): %s",
                     host, (unsigned)port, strerror(e));
        return -1;
    }
    if (rc != 0) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int wait_ms = timeout_ms > 0u ? (int)timeout_ms : 15000;
        int prc;
        do {
            prc = poll(&pfd, 1, wait_ms);
        } while (prc < 0 && errno == EINTR);
        if (prc <= 0) {
            close(fd);
            tp_set_error(error, error_size, "connect(%s:%u) %s",
                         host, (unsigned)port,
                         prc == 0 ? "timed out" : strerror(errno));
            return -1;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
            close(fd);
            tp_set_error(error, error_size, "connect(%s:%u): %s",
                         host, (unsigned)port, strerror(so_err ? so_err : errno));
            return -1;
        }
    }

    if (!set_nonblock(fd, false)) {
        close(fd);
        tp_set_error(error, error_size, "fcntl(~O_NONBLOCK): %s", strerror(errno));
        return -1;
    }
    ergo_tp_tune_socket(fd);
    return fd;
}

bool ergo_tp_connect(ergo_tp_conn *conn,
                     const char   *host0,
                     uint16_t      port0,
                     const char   *host1,
                     uint16_t      port1,
                     uint32_t      timeout_ms,
                     char         *error,
                     size_t        error_size)
{
    if (!conn) {
        tp_set_error(error, error_size, "ergo_tp_connect: NULL conn");
        return false;
    }
    ergo_tp_conn_close(conn);
    conn->is_server = false;

    conn->fd0 = connect_one(host0, port0, timeout_ms, error, error_size);
    if (conn->fd0 < 0) return false;

    if (host1 && host1[0] != '\0' && port1 > 0u) {
        conn->fd1 = connect_one(host1, port1, timeout_ms, error, error_size);
        if (conn->fd1 < 0) {
            ergo_tp_conn_close(conn);
            return false;
        }
    }
    return true;
}

bool ergo_tp_send_all(int fd, const void *buf, size_t len, char *error, size_t error_size)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            tp_set_error(error, error_size, "send(%zu/%zu): %s",
                         sent, len, n == 0 ? "peer closed" : strerror(errno));
            return false;
        }
    }
    return true;
}

bool ergo_tp_send_two(int fd, const void *b0, size_t l0, const void *b1, size_t l1,
                      char *error, size_t error_size)
{
    struct iovec iov[2];
    iov[0].iov_base = (void *)b0;
    iov[0].iov_len = l0;
    iov[1].iov_base = (void *)b1;
    iov[1].iov_len = l1;
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    int idx = (l0 > 0u) ? 0 : 1;
    while (idx < 2) {
        if (iov[idx].iov_len == 0u) { idx++; continue; }
        msg.msg_iov = &iov[idx];
        msg.msg_iovlen = (size_t)(2 - idx);
        ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (n > 0) {
            size_t rem = (size_t)n;
            while (idx < 2 && rem > 0u) {
                if (rem >= iov[idx].iov_len) {
                    rem -= iov[idx].iov_len;
                    iov[idx].iov_len = 0u;
                    idx++;
                } else {
                    iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                    iov[idx].iov_len -= rem;
                    rem = 0u;
                }
            }
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            tp_set_error(error, error_size, "sendmsg(): %s",
                         n == 0 ? "peer closed" : strerror(errno));
            return false;
        }
    }
    return true;
}

bool ergo_tp_recv_all(int fd, void *buf, size_t len, char *error, size_t error_size)
{
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n > 0) {
            got += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            tp_set_error(error, error_size, "recv(%zu/%zu): %s",
                         got, len, n == 0 ? "peer closed" : strerror(errno));
            return false;
        }
    }
#ifdef TCP_QUICKACK
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return true;
}

int ergo_tp_try_recv_all(int fd, void *buf, size_t len, char *error, size_t error_size)
{
    if (fd < 0 || len == 0u) return 0;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int prc = poll(&pfd, 1, 0);
    if (prc == 0) return 0;
    if (prc < 0) {
        if (errno == EINTR) return 0;
        tp_set_error(error, error_size, "poll(try_recv): %s", strerror(errno));
        return -1;
    }
    if (!ergo_tp_recv_all(fd, buf, len, error, error_size)) return -1;
    return 1;
}

bool ergo_tp_exchange_fd(int         fd,
                         const void *send_buf,
                         void       *recv_buf,
                         size_t      len,
                         char       *error,
                         size_t      error_size)
{
    if (len == 0u) return true;
    const uint8_t *sp = (const uint8_t *)send_buf;
    uint8_t *rp = (uint8_t *)recv_buf;
    size_t sent = 0u, got = 0u;

    /* Fast path for small payloads <= 64 KiB that always fit in 32 MiB socket buffer:
     * send() returns immediately in one syscall, followed by recv_all() without fcntl overhead. */
    if (len <= 65536u) {
        if (!ergo_tp_send_all(fd, sp, len, error, error_size)) return false;
        return ergo_tp_recv_all(fd, rp, len, error, error_size);
    }

    if (!set_nonblock(fd, true)) {
        tp_set_error(error, error_size, "exchange set_nonblock(true): %s", strerror(errno));
        return false;
    }

    bool ok = true;
    while (sent < len || got < len) {
        bool progressed = false;
        while (sent < len) {
            ssize_t n = send(fd, sp + sent, len - sent, MSG_NOSIGNAL);
            if (n > 0) { sent += (size_t)n; progressed = true; }
            else if (n < 0 && errno == EINTR) continue;
            else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            else {
                tp_set_error(error, error_size, "exchange send(%zu/%zu): %s",
                             sent, len, strerror(errno));
                ok = false;
                break;
            }
        }
        if (!ok) break;
        while (got < len) {
            ssize_t n = recv(fd, rp + got, len - got, 0);
            if (n > 0) { got += (size_t)n; progressed = true; }
            else if (n < 0 && errno == EINTR) continue;
            else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            else {
                tp_set_error(error, error_size, "exchange recv(%zu/%zu): %s",
                             got, len, n == 0 ? "peer closed" : strerror(errno));
                ok = false;
                break;
            }
        }
        if (!ok) break;
        if (sent < len || got < len) {
            if (progressed) continue;
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = (short)((sent < len ? POLLOUT : 0) | (got < len ? POLLIN : 0));
            pfd.revents = 0;
            int prc = poll(&pfd, 1, 30000);
            if (prc < 0 && errno == EINTR) continue;
            if (prc <= 0) {
                tp_set_error(error, error_size, "exchange poll(): %s",
                             prc == 0 ? "timeout" : strerror(errno));
                ok = false;
                break;
            }
        }
    }

    (void)set_nonblock(fd, false);
#ifdef TCP_QUICKACK
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return ok;
}

bool ergo_tp_exchange(ergo_tp_conn *conn,
                      const void   *send_buf,
                      void         *recv_buf,
                      size_t        len,
                      bool          use_dual,
                      char         *error,
                      size_t        error_size)
{
    if (!conn || conn->fd0 < 0) {
        tp_set_error(error, error_size, "ergo_tp_exchange: disconnected");
        return false;
    }
    if (len == 0u) return true;
    if (!use_dual || conn->fd1 < 0 || len < 65536u) {
        return ergo_tp_exchange_fd(conn->fd0, send_buf, recv_buf, len, error, error_size);
    }

    /* Full-duplex dual-link striped 50/50 exchange across fd0 and fd1 in a single poll loop! */
    const size_t half0 = (len / 2u) & ~(size_t)63u;
    const size_t half1 = len - half0;

    const uint8_t *sp[2] = { (const uint8_t *)send_buf, (const uint8_t *)send_buf + half0 };
    uint8_t       *rp[2] = { (uint8_t *)recv_buf,       (uint8_t *)recv_buf + half0 };
    size_t         lens[2] = { half0, half1 };
    size_t         sent[2] = { 0u, 0u };
    size_t         got[2]  = { 0u, 0u };
    int            fds[2]  = { conn->fd0, conn->fd1 };

    if (!set_nonblock(fds[0], true) || !set_nonblock(fds[1], true)) {
        (void)set_nonblock(fds[0], false);
        (void)set_nonblock(fds[1], false);
        tp_set_error(error, error_size, "dual exchange set_nonblock: %s", strerror(errno));
        return false;
    }

    bool ok = true;
    while (sent[0] < lens[0] || got[0] < lens[0] ||
           sent[1] < lens[1] || got[1] < lens[1]) {
        bool progressed = false;
        for (int i = 0; i < 2; ++i) {
            while (sent[i] < lens[i]) {
                ssize_t n = send(fds[i], sp[i] + sent[i], lens[i] - sent[i], MSG_NOSIGNAL);
                if (n > 0) { sent[i] += (size_t)n; progressed = true; }
                else if (n < 0 && errno == EINTR) continue;
                else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                else {
                    tp_set_error(error, error_size, "dual exchange link%d send: %s",
                                 i, strerror(errno));
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
            while (got[i] < lens[i]) {
                ssize_t n = recv(fds[i], rp[i] + got[i], lens[i] - got[i], 0);
                if (n > 0) { got[i] += (size_t)n; progressed = true; }
                else if (n < 0 && errno == EINTR) continue;
                else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                else {
                    tp_set_error(error, error_size, "dual exchange link%d recv: %s",
                                 i, n == 0 ? "peer closed" : strerror(errno));
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        if (!ok) break;
        if (sent[0] < lens[0] || got[0] < lens[0] ||
            sent[1] < lens[1] || got[1] < lens[1]) {
            if (progressed) continue;
            struct pollfd pfds[2];
            for (int i = 0; i < 2; ++i) {
                pfds[i].fd = fds[i];
                pfds[i].events = (short)((sent[i] < lens[i] ? POLLOUT : 0) |
                                         (got[i]  < lens[i] ? POLLIN  : 0));
                pfds[i].revents = 0;
            }
            int prc = poll(pfds, 2, 30000);
            if (prc < 0 && errno == EINTR) continue;
            if (prc <= 0) {
                tp_set_error(error, error_size, "dual exchange poll(): %s",
                             prc == 0 ? "timeout" : strerror(errno));
                ok = false;
                break;
            }
        }
    }

    (void)set_nonblock(fds[0], false);
    (void)set_nonblock(fds[1], false);
#ifdef TCP_QUICKACK
    int one = 1;
    (void)setsockopt(fds[0], IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
    (void)setsockopt(fds[1], IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return ok;
}

bool ergo_tp_do_handshake(ergo_tp_conn            *conn,
                          const ergo_tp_handshake *local,
                          ergo_tp_handshake       *out_peer,
                          char                    *error,
                          size_t                   error_size)
{
    if (!conn || conn->fd0 < 0 || !local) {
        tp_set_error(error, error_size, "handshake: invalid arguments");
        return false;
    }
    ergo_tp_handshake peer;
    memset(&peer, 0, sizeof(peer));
    if (!ergo_tp_exchange_fd(conn->fd0, local, &peer, sizeof(peer), error, error_size)) {
        return false;
    }
    if (peer.magic != ERGO_TP_MAGIC || peer.version != ERGO_TP_VERSION) {
        tp_set_error(error, error_size,
                     "handshake bad magic/version: got 0x%llx v%u",
                     (unsigned long long)peer.magic, peer.version);
        return false;
    }
    if (peer.role == local->role || (peer.role != 0u && peer.role != 1u)) {
        tp_set_error(error, error_size,
                     "handshake role mismatch: local=%u peer=%u",
                     local->role, peer.role);
        return false;
    }
    if (peer.active_layers != local->active_layers ||
        peer.max_context != local->max_context ||
        peer.chunk_tokens != local->chunk_tokens ||
        peer.q_heads_r0 != local->q_heads_r0 ||
        peer.q_heads_r1 != local->q_heads_r1 ||
        peer.kv_heads_r0 != local->kv_heads_r0 ||
        peer.kv_heads_r1 != local->kv_heads_r1 ||
        peer.shared_inter_r0 != local->shared_inter_r0 ||
        peer.shared_inter_r1 != local->shared_inter_r1 ||
        peer.dense_inter_r0 != local->dense_inter_r0 ||
        peer.dense_inter_r1 != local->dense_inter_r1 ||
        peer.vocab_r0 != local->vocab_r0 ||
        peer.vocab_r1 != local->vocab_r1 ||
        peer.static_q8 != local->static_q8 ||
        peer.wire_bf16 != local->wire_bf16 ||
        peer.has_link1 != local->has_link1) {
        tp_set_error(error, error_size,
                     "handshake config mismatch (layers=%u/%u ctx=%llu/%llu chunk=%u/%u "
                     "q8=%u/%u bf16=%u/%u link1=%u/%u)",
                     local->active_layers, peer.active_layers,
                     (unsigned long long)local->max_context, (unsigned long long)peer.max_context,
                     local->chunk_tokens, peer.chunk_tokens,
                     local->static_q8, peer.static_q8,
                     local->wire_bf16, peer.wire_bf16,
                     local->has_link1, peer.has_link1);
        return false;
    }
    if (memcmp(local->model_sha256, peer.model_sha256, 32u) != 0) {
        tp_set_error(error, error_size, "handshake model_sha256 mismatch between ranks");
        return false;
    }
    if (out_peer) *out_peer = peer;
    return true;
}

bool ergo_tp_parse_endpoint(const char *spec,
                            uint16_t    default_port,
                            char       *host_out,
                            size_t      host_out_size,
                            uint16_t   *port_out)
{
    if (!spec || spec[0] == '\0' || !host_out || host_out_size == 0u || !port_out) {
        return false;
    }
    const char *colon = strrchr(spec, ':');
    if (colon) {
        size_t hlen = (size_t)(colon - spec);
        if (hlen == 0u || hlen >= host_out_size) return false;
        memcpy(host_out, spec, hlen);
        host_out[hlen] = '\0';
        char *end = NULL;
        unsigned long p = strtoul(colon + 1, &end, 10);
        if (!end || *end != '\0' || p == 0ul || p > 65535ul) return false;
        *port_out = (uint16_t)p;
        return true;
    }
    size_t hlen = strlen(spec);
    if (hlen >= host_out_size) return false;
    memcpy(host_out, spec, hlen + 1u);
    *port_out = default_port;
    return true;
}

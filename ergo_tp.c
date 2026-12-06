#include "ergo_tp.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static void tp_set_error(char *error, size_t size, const char *fmt, ...)
{
    if (!error || size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, size, fmt, ap);
    va_end(ap);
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
    if (!k3_tp_exchange_fd(conn->fd0, local, &peer, sizeof(peer), error, error_size)) {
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

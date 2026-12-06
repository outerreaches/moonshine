#ifndef ERGO_TP_H
#define ERGO_TP_H

#include "k3_tp.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_TP_MAGIC   UINT64_C(0x4552474F54503201) /* "ERGOTP2\x01" */
#define ERGO_TP_VERSION 3u

#define ERGO_TP_DEFAULT_PORT0 51810u /* Activation RPC (link0) */
#define ERGO_TP_DEFAULT_PORT1 51811u /* Async Tier-2 expert fill / bulk stripe (link1) */

typedef enum {
    ERGO_TP_CMD_STEP_START   = 1,
    ERGO_TP_CMD_MOE_DISPATCH = 2,
    ERGO_TP_CMD_RESET_KV     = 3,
    ERGO_TP_CMD_TRUNCATE_KV  = 4,
    ERGO_TP_CMD_STEP_COMMIT  = 5,
    ERGO_TP_CMD_STEP_ABORT   = 6,
    ERGO_TP_CMD_SHUTDOWN     = 7,
    ERGO_TP_CMD_PING         = 8,
    ERGO_TP_CMD_EXPORT_KV    = 9,
    ERGO_TP_CMD_IMPORT_KV    = 10,
} ergo_tp_cmd;

typedef enum {
    ERGO_TP_FILL_RAW      = 10, /* Payload = canonical uncompressed MXFP4 (35,651,584 B) */
    ERGO_TP_FILL_MZG2     = 11, /* Payload = compressed MZG2-Ergo block bytes */
    ERGO_TP_FILL_RESET    = 12, /* Barrier: acknowledge all prior fills and reset */
    ERGO_TP_FILL_SHUTDOWN = 13,
} ergo_tp_fill_cmd;

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t role;           /* 0 = Rank 0 (Gorgon master), 1 = Rank 1 (Sparky follower) */
    uint32_t active_layers;
    uint32_t chunk_tokens;
    uint64_t max_context;
    uint32_t q_heads_r0;
    uint32_t q_heads_r1;
    uint32_t kv_heads_r0;
    uint32_t kv_heads_r1;
    uint32_t shared_inter_r0;
    uint32_t shared_inter_r1;
    uint32_t dense_inter_r0;
    uint32_t dense_inter_r1;
    uint32_t vocab_r0;
    uint32_t vocab_r1;
    uint32_t static_q8;      /* 0 or 1 */
    uint32_t wire_bf16;      /* 0 = F32 decode wire, 1 = BF16 decode wire */
    uint32_t r1_total_slots; /* Filled by Rank 1: flat GPU expert slots in Sparky RAM */
    uint32_t has_link1;      /* 0 or 1: whether link1 is connected */
    uint32_t r1_has_mzg2;    /* Filled by Rank 1: 1 if local MZG2 NVMe store is open */
    uint8_t  model_sha256[32];
} ergo_tp_handshake;

#define ERGO_TP_STEP_FLAG_WANT_LOGITS 1u /* bit 0: compute logits for last token */
#define ERGO_TP_STEP_FLAG_ALL_LOGITS  2u /* bit 1: compute logits for all rows (speculative verify) */

typedef struct {
    uint32_t cmd;            /* ergo_tp_cmd */
    uint32_t flags;          /* ERGO_TP_STEP_FLAG_* */
    uint64_t arg0;           /* start_pos / target_len / new_committed_len / layer */
    uint32_t arg1;           /* num_tokens / num_experts */
    uint32_t arg2;           /* total_rows / payload_bytes */
} ergo_tp_msg_hdr;

#define ERGO_TP_MOE_TASK_CACHE_HIT  0u /* Compute from resident L2 slot sparky_slot */
#define ERGO_TP_MOE_TASK_LOCAL_NVME 1u /* Stream expert_id from Rank-1 local MZG2 NVMe */
#define ERGO_TP_MOE_TASK_ADMIT_L2   2u /* Combined with LOCAL_NVME: decode directly into sparky_slot */

typedef struct {
    uint32_t sparky_slot;    /* Flat slot index in [0, r1_total_slots) */
    uint32_t row_count;      /* Number of tokens routed to this expert (1 in decode) */
    uint32_t expert_id;      /* Expert ID in [0, 256) when flags & LOCAL_NVME */
    uint32_t flags;          /* ERGO_TP_MOE_TASK_* */
} ergo_tp_moe_task;

typedef struct {
    uint32_t cmd;            /* ergo_tp_fill_cmd */
    uint32_t sparky_slot;
    uint32_t layer;
    uint32_t expert_id;
    uint64_t seq;
    uint64_t payload_bytes;
} ergo_tp_fill_hdr;

typedef struct {
    uint64_t seq;
    uint32_t sparky_slot;
    uint32_t status;         /* 0 = OK, non-zero = error */
} ergo_tp_fill_ack;

typedef k3_tp_conn ergo_tp_conn;

#define ergo_tp_conn_init        k3_tp_conn_init
#define ergo_tp_conn_close       k3_tp_conn_close
#define ergo_tp_disconnect_client k3_tp_disconnect_client
#define ergo_tp_tune_socket      k3_tp_tune_socket
#define ergo_tp_listen           k3_tp_listen
#define ergo_tp_accept           k3_tp_accept
#define ergo_tp_connect          k3_tp_connect
#define ergo_tp_send_all         k3_tp_send_all
#define ergo_tp_send_two         k3_tp_send_two
#define ergo_tp_recv_all         k3_tp_recv_all
#define ergo_tp_try_recv_all     k3_tp_try_recv_all
#define ergo_tp_exchange_fd      k3_tp_exchange_fd
#define ergo_tp_exchange         k3_tp_exchange
#define ergo_tp_parse_endpoint   k3_tp_parse_endpoint

/* Strict bidirectional handshake over fd0. Validates all split/model/config parameters.
 * On Rank 0: fills out_peer->r1_total_slots from Rank 1's handshake. */
bool ergo_tp_do_handshake(ergo_tp_conn            *conn,
                          const ergo_tp_handshake *local,
                          ergo_tp_handshake       *out_peer,
                          char                    *error,
                          size_t                   error_size);

#ifdef __cplusplus
}
#endif

#endif /* ERGO_TP_H */

#ifndef ERGO_TP_H
#define ERGO_TP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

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

typedef struct {
    int  fd0;                /* Activation RPC socket (link0) */
    int  fd1;                /* Optional secondary socket (link1, -1 if unused) */
    int  listen_fd0;
    int  listen_fd1;
    bool is_server;
} ergo_tp_conn;

/* Initialize connection struct to closed state. */
void ergo_tp_conn_init(ergo_tp_conn *conn);
void ergo_tp_conn_close(ergo_tp_conn *conn);

/* Tune socket options (TCP_NODELAY, TCP_QUICKACK, SO_BUSY_POLL, 32 MiB buffers). */
void ergo_tp_tune_socket(int fd);

/* Rank 1 (follower): bind and listen on host0:port0 (and optional host1:port1 if port1 > 0).
 * Passing NULL or "" for host binds INADDR_ANY. If out_port0/out_port1 != NULL, writes bound port. */
bool ergo_tp_listen(ergo_tp_conn *conn,
                    const char   *host0,
                    uint16_t      port0,
                    const char   *host1,
                    uint16_t      port1,
                    uint16_t     *out_port0,
                    uint16_t     *out_port1,
                    char         *error,
                    size_t        error_size);

/* Rank 1 (follower): accept Rank 0 on link0 (and link1 if listening on link1).
 * Closes any previous accepted client fds first while keeping listeners open. */
bool ergo_tp_accept(ergo_tp_conn *conn,
                    char         *error,
                    size_t        error_size);

/* Rank 1: close accepted client fds while keeping listen sockets open for reconnection. */
void ergo_tp_disconnect_client(ergo_tp_conn *conn);

/* Rank 0 (master): connect to Rank 1 on host0:port0 (and optional host1:port1 if host1 != NULL). */
bool ergo_tp_connect(ergo_tp_conn *conn,
                     const char   *host0,
                     uint16_t      port0,
                     const char   *host1,
                     uint16_t      port1,
                     uint32_t      timeout_ms,
                     char         *error,
                     size_t        error_size);

/* Strict bidirectional handshake over fd0. Validates all split/model/config parameters.
 * On Rank 0: fills out_peer->r1_total_slots from Rank 1's handshake. */
bool ergo_tp_do_handshake(ergo_tp_conn            *conn,
                          const ergo_tp_handshake *local,
                          ergo_tp_handshake       *out_peer,
                          char                    *error,
                          size_t                   error_size);

/* Exact blocking send/recv all bytes on a single socket fd (handles EINTR/partial I/O). */
bool ergo_tp_send_all(int fd, const void *buf, size_t len, char *error, size_t error_size);
bool ergo_tp_send_two(int fd, const void *b0, size_t l0, const void *b1, size_t l1,
                      char *error, size_t error_size);
bool ergo_tp_recv_all(int fd, void *buf, size_t len, char *error, size_t error_size);

/* Non-blocking try-recv of exact `len` bytes if data is immediately readable.
 * Returns 1 if full message received, 0 if no data ready yet, -1 on EOF/error. */
int ergo_tp_try_recv_all(int fd, void *buf, size_t len, char *error, size_t error_size);

/* Full-duplex concurrent send+recv of `len` bytes on a single fd using poll() + O_NONBLOCK.
 * Eliminates half-duplex stall for all-reduce exchanges. */
bool ergo_tp_exchange_fd(int         fd,
                         const void *send_buf,
                         void       *recv_buf,
                         size_t      len,
                         char       *error,
                         size_t      error_size);

/* Full-duplex exchange across link0 (or striped 50/50 across link0+link1 when use_dual &&
 * fd1 >= 0 && len >= 65536). Caller must ensure link1 is not concurrently used by fill thread. */
bool ergo_tp_exchange(ergo_tp_conn *conn,
                      const void   *send_buf,
                      void         *recv_buf,
                      size_t        len,
                      bool          use_dual,
                      char         *error,
                      size_t        error_size);

/* Parse "host:port" or "host" (defaulting to default_port) into host_out and port_out. */
bool ergo_tp_parse_endpoint(const char *spec,
                            uint16_t    default_port,
                            char       *host_out,
                            size_t      host_out_size,
                            uint16_t   *port_out);

#ifdef __cplusplus
}
#endif

#endif /* ERGO_TP_H */

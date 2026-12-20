#ifndef K3_TP_H
#define K3_TP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Model-agnostic dual-link USB4/TCP transport + K3/K3.1 Pro EP=2 wire protocol.
 *
 * The socket transport layer (k3_tp_conn, k3_tp_listen/accept/connect,
 * k3_tp_send_all/send_two/recv_all/try_recv_all, k3_tp_exchange_fd/exchange,
 * k3_tp_parse_endpoint) is shared across all Moonshine distributed runtimes
 * (Amazon Ergo TP=2+EP=2, Kimi K3/K3.1 Pro EP=2, and future MoE models).
 */

#define K3_TP_MAGIC         UINT64_C(0x4B33455032303031) /* "K3EP2001" */
#define K3_TP_VERSION       2u

/* Capability bitmask advertised in k3_tp_handshake.capabilities (K3_TP_VERSION >= 2). */
#define K3_TP_CAP_PREFILL_WAVES        (1u << 0) /* Multi-wave MOE_PREFILL (>512 tokens) */
#define K3_TP_CAP_PREFILL_REUSE_LATENT (1u << 1) /* K3_TP_PREFILL_FLAG_REUSE_LATENT */
#define K3_TP_CAP_R1_PREFETCH          (1u << 2) /* Zero-reply K3_TP_CMD_MOE_PREFETCH */
#define K3_TP_CAP_STATS                (1u << 3) /* Follower telemetry snapshot via K3_TP_CMD_STATS */

#define K3_TP_ACK_OK                   1u        /* Expected uint32_t ACK for PING / RESET_CACHE */
#define K3_TP_STATS_FLAG_DRAIN_PF      1u        /* Drain follower pf_ring before snapshotting stats */

#define K3_TP_DEFAULT_PORT0 51820u /* Activation / MoE RPC (link0) */
#define K3_TP_DEFAULT_PORT1 51821u /* Async Tier-2 expert fill (link1) */

typedef enum {
    K3_TP_CMD_MOE_DECODE   = 1, /* Decode MoE dispatch: returns N x latent_dim BF16 */
    K3_TP_CMD_MOE_PREFILL  = 2, /* Prefill MoE dispatch: returns T x latent_dim FP32 partial */
    K3_TP_CMD_RESET_CACHE  = 3, /* Barrier: reset remote L2 cache state */
    K3_TP_CMD_SHUTDOWN     = 4,
    K3_TP_CMD_PING         = 5,
    K3_TP_CMD_MOE_PREFETCH = 6, /* Zero-reply decode NVMe prefetch hint (ids packed in arg1/arg2) */
    K3_TP_CMD_STATS        = 7, /* Snapshot cumulative follower counters (returns k3_tp_follower_stats) */
} k3_tp_cmd;

typedef enum {
    K3_TP_FILL_RAW      = 10, /* Payload = canonical uncompressed MXFP4 (17,547,264 B) */
    K3_TP_FILL_MZG2     = 11, /* Payload = compressed K3 MZG2 block bytes */
    K3_TP_FILL_RESET    = 12, /* Barrier: acknowledge all prior fills */
    K3_TP_FILL_SHUTDOWN = 13,
} k3_tp_fill_cmd;

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t role;               /* 0 = Rank 0 (master), 1 = Rank 1 (follower) */
    uint32_t moe_layers;         /* 92 for K3 / K3.1 Pro */
    uint32_t experts_per_layer;  /* 896 (K3 / K3.1 Pro) */
    uint32_t top_k;              /* 16 */
    uint32_t latent_dim;         /* 3584 */
    uint32_t expert_hidden;      /* 3072 */
    uint32_t expert_bytes;       /* 17,547,264 */
    uint32_t r1_total_slots;     /* Filled by Rank 1: resident L2 expert slots */
    uint32_t has_link1;          /* 0 or 1 */
    uint32_t r1_has_mzg2;        /* Filled by Rank 1: 1 if local MZG2 store is open */
    uint32_t max_prefill_tokens; /* Max chunk tokens per MOE_PREFILL (8192) */
    uint32_t max_prefill_rows;   /* Max rows per MOE_PREFILL wave (16384) */
    uint32_t capabilities;       /* K3_TP_CAP_* bitmask */
    uint32_t reserved;           /* Must be 0 */
    uint64_t model_layout_crc64; /* Layout identity guard (0 skips check if synthetic) */
} k3_tp_handshake;

typedef struct {
    uint32_t cmd;    /* k3_tp_cmd */
    uint32_t flags;
    uint64_t arg0;   /* layer (1..92) */
    uint32_t arg1;   /* num_tasks */
    uint32_t arg2;   /* num_tokens (1 in decode, T in prefill) */
} k3_tp_msg_hdr;

#define K3_TP_MOE_TASK_CACHE_HIT  0u /* Compute from resident L2 slot r1_slot */
#define K3_TP_MOE_TASK_LOCAL_NVME 1u /* Stream expert_id from Rank-1 local MZG2 NVMe */
#define K3_TP_MOE_TASK_ADMIT_L2   2u /* Combined with LOCAL_NVME: decode directly into r1_slot */

/* Optional hdr.flags bits for K3_TP_CMD_MOE_PREFILL multi-wave dispatch. */
#define K3_TP_PREFILL_FLAG_REUSE_LATENT 1u /* Reuse h_latent_in from wave 0 of same layer */

typedef struct {
    uint32_t r1_slot;    /* Flat L2 slot index in [0, r1_total_slots) */
    uint32_t row_count;  /* Number of tokens routed to this expert (1 in decode) */
    uint32_t expert_id;  /* Logical expert ID in [0, experts_per_layer) */
    uint32_t flags;      /* K3_TP_MOE_TASK_* */
} k3_tp_moe_task;

typedef struct {
    uint32_t cmd;           /* k3_tp_fill_cmd */
    uint32_t r1_slot;
    uint32_t layer;
    uint32_t expert_id;
    uint64_t seq;
    uint64_t payload_bytes;
} k3_tp_fill_hdr;

typedef struct {
    uint64_t seq;
    uint32_t r1_slot;
    uint32_t status;        /* 0 = OK, non-zero = error */
} k3_tp_fill_ack;

/* Fixed-size 128-byte cumulative telemetry snapshot returned by K3_TP_CMD_STATS.
 * Callers take before/after snapshots to compute exact per-arm/per-request deltas. */
typedef struct {
    uint64_t local_nvme_reads;        /* Demand NVMe expert reads completed on Rank 1 */
    uint64_t demand_read_bytes;       /* Actual Rank-1 demand NVMe physical bytes completed */
    uint64_t l2_hit_execs;            /* Resident L2 cache hits executed on Rank 1 */
    uint64_t fills_completed;         /* Async link1 fills completed on Rank 1 */
    uint64_t pf_submitted;            /* Rank-1 R-Lens prefetches submitted to pf_ring */
    uint64_t pf_matched;              /* Rank-1 R-Lens prefetches matched by decode task */
    uint64_t pf_ready_at_first_check; /* Matched Rank-1 prefetches ready on initial peek */
    uint64_t pf_wait_count;           /* Matched Rank-1 prefetches needing io_wait after peek */
    uint64_t pf_wait_ns;              /* Nanoseconds blocked waiting on matched Rank-1 prefetches */
    uint64_t pf_drain_ns;             /* Nanoseconds blocked draining unmatched Rank-1 prefetches */
    uint64_t pf_read_bytes;           /* Actual completed Rank-1 pf_ring physical read bytes (total) */
    uint64_t pf_matched_bytes;        /* Actual completed Rank-1 pf_ring bytes for matched tasks */
    uint64_t pf_false_bytes;          /* Actual completed Rank-1 pf_ring bytes for unmatched prefetches */
    uint64_t reserved[3];
} k3_tp_follower_stats;

typedef struct {
    int  fd0;        /* Primary RPC socket (link0) */
    int  fd1;        /* Optional secondary socket (link1, -1 if unused) */
    int  listen_fd0;
    int  listen_fd1;
    bool is_server;
} k3_tp_conn;

/* ---- Model-agnostic dual-link TCP transport primitives ---- */

void k3_tp_conn_init(k3_tp_conn *conn);
void k3_tp_conn_close(k3_tp_conn *conn);
void k3_tp_disconnect_client(k3_tp_conn *conn);
void k3_tp_tune_socket(int fd);

bool k3_tp_listen(k3_tp_conn *conn,
                  const char *host0,
                  uint16_t    port0,
                  const char *host1,
                  uint16_t    port1,
                  uint16_t   *out_port0,
                  uint16_t   *out_port1,
                  char       *error,
                  size_t      error_size);

bool k3_tp_accept(k3_tp_conn *conn,
                  char       *error,
                  size_t      error_size);

bool k3_tp_connect(k3_tp_conn *conn,
                   const char *host0,
                   uint16_t    port0,
                   const char *host1,
                   uint16_t    port1,
                   uint32_t    timeout_ms,
                   char       *error,
                   size_t      error_size);

bool k3_tp_send_all(int fd, const void *buf, size_t len, char *error, size_t error_size);
bool k3_tp_send_two(int fd, const void *b0, size_t l0, const void *b1, size_t l1,
                    char *error, size_t error_size);
bool k3_tp_recv_all(int fd, void *buf, size_t len, char *error, size_t error_size);
int  k3_tp_try_recv_all(int fd, void *buf, size_t len, char *error, size_t error_size);

bool k3_tp_exchange_fd(int         fd,
                       const void *send_buf,
                       void       *recv_buf,
                       size_t      len,
                       char       *error,
                       size_t      error_size);

bool k3_tp_exchange(k3_tp_conn *conn,
                    const void *send_buf,
                    void       *recv_buf,
                    size_t      len,
                    bool        use_dual,
                    char       *error,
                    size_t      error_size);

bool k3_tp_parse_endpoint(const char *spec,
                          uint16_t    default_port,
                          char       *host_out,
                          size_t      host_out_size,
                          uint16_t   *port_out);

/* ---- K3 / K3.1 Pro EP=2 handshake ---- */

bool k3_tp_do_handshake(k3_tp_conn            *conn,
                        const k3_tp_handshake *local,
                        k3_tp_handshake       *out_peer,
                        char                  *error,
                        size_t                 error_size);

#ifdef __cplusplus
}
#endif

#endif /* K3_TP_H */

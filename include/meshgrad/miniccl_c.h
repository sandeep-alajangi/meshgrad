#ifndef MESHGRAD_MINICCL_C_H
#define MESHGRAD_MINICCL_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct meshgrad_comm meshgrad_comm_t;

/* Reduce ops matching meshgrad::ReduceOp */
#define MESHGRAD_OP_SUM 0
#define MESHGRAD_OP_AVG 1
#define MESHGRAD_OP_MAX 2
#define MESHGRAD_OP_MIN 3

/* AllReduce algorithms matching meshgrad::AllReduceAlgo */
#define MESHGRAD_ALGO_AUTO 0
#define MESHGRAD_ALGO_RING 1
#define MESHGRAD_ALGO_RABENSEIFNER 2
#define MESHGRAD_ALGO_TREE 3

/* Create a POSIX SHM communicator for (rank, world_size, rendezvous_id). */
meshgrad_comm_t* meshgrad_comm_create_shm(
    int rank, int world_size, const char* rendezvous_id, size_t slot_bytes);

/* Create a TCP communicator for (rank, world_size, host, base_port). */
meshgrad_comm_t* meshgrad_comm_create_tcp(
    int rank, int world_size, const char* host, uint16_t base_port);

/* Split communicator by (color, key) into disjoint sub-communicators. */
meshgrad_comm_t* meshgrad_comm_split(meshgrad_comm_t* comm, int color, int key);

/* Destroy communicator and release local resources (and unlink SHM cleanly). */
void meshgrad_comm_destroy(meshgrad_comm_t* comm);

int meshgrad_comm_rank(const meshgrad_comm_t* comm);
int meshgrad_comm_world_size(const meshgrad_comm_t* comm);

int meshgrad_barrier(meshgrad_comm_t* comm);

int meshgrad_send(meshgrad_comm_t* comm, const void* buf, size_t bytes, int dst, uint32_t tag);
int meshgrad_recv(meshgrad_comm_t* comm, void* buf, size_t bytes, int src, uint32_t tag);
int meshgrad_sendrecv(
    meshgrad_comm_t* comm,
    const void* send_buf,
    size_t send_bytes,
    int dst,
    void* recv_buf,
    size_t recv_bytes,
    int src,
    uint32_t tag);

int meshgrad_broadcast(meshgrad_comm_t* comm, void* buf, size_t bytes, int root);

int meshgrad_all_reduce_f32(
    meshgrad_comm_t* comm, float* buf, size_t count, int op, int algo);

int meshgrad_all_reduce_f64(
    meshgrad_comm_t* comm, double* buf, size_t count, int op, int algo);

int meshgrad_reduce_scatter_f32(
    meshgrad_comm_t* comm,
    const float* send_buf,
    float* recv_buf,
    size_t recv_count,
    int op,
    int algo);

int meshgrad_all_gather(
    meshgrad_comm_t* comm, const void* send_buf, void* recv_buf, size_t send_bytes, int algo);

int meshgrad_all_to_all(
    meshgrad_comm_t* comm, const void* send_buf, void* recv_buf, size_t bytes_per_peer);

int meshgrad_all_to_all_v(
    meshgrad_comm_t* comm,
    const void* send_buf,
    const size_t* send_counts,
    const size_t* send_displs,
    void* recv_buf,
    const size_t* recv_counts,
    const size_t* recv_displs);

void meshgrad_unlink_shm(const char* rendezvous_id);

const char* meshgrad_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* MESHGRAD_MINICCL_C_H */

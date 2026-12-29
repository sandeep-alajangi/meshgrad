#include "meshgrad/miniccl_c.h"
#include "meshgrad/miniccl.hpp"

#include <exception>
#include <memory>
#include <string>

struct meshgrad_comm {
  std::unique_ptr<meshgrad::Communicator> impl;
};

namespace {
thread_local std::string g_last_error;

int set_error(const std::exception& e) noexcept {
  try {
    g_last_error = e.what();
  } catch (...) {
  }
  return -1;
}

meshgrad::ReduceOp to_reduce_op(int op) {
  switch (op) {
    case MESHGRAD_OP_SUM: return meshgrad::ReduceOp::Sum;
    case MESHGRAD_OP_AVG: return meshgrad::ReduceOp::Avg;
    case MESHGRAD_OP_MAX: return meshgrad::ReduceOp::Max;
    case MESHGRAD_OP_MIN: return meshgrad::ReduceOp::Min;
    default: return meshgrad::ReduceOp::Sum;
  }
}

meshgrad::AllReduceAlgo to_algo(int algo) {
  switch (algo) {
    case MESHGRAD_ALGO_AUTO: return meshgrad::AllReduceAlgo::Auto;
    case MESHGRAD_ALGO_RING: return meshgrad::AllReduceAlgo::Ring;
    case MESHGRAD_ALGO_RABENSEIFNER: return meshgrad::AllReduceAlgo::Rabenseifner;
    case MESHGRAD_ALGO_TREE: return meshgrad::AllReduceAlgo::Tree;
    default: return meshgrad::AllReduceAlgo::Auto;
  }
}
} // namespace

extern "C" {

meshgrad_comm_t* meshgrad_comm_create_shm(
    int rank, int world_size, const char* rendezvous_id, size_t slot_bytes) {
  try {
    g_last_error.clear();
    const size_t sb = slot_bytes == 0 ? 512 * 1024 : slot_bytes;
    auto c = meshgrad::Communicator::create_posix_shm(
        rank, world_size, rendezvous_id ? rendezvous_id : "meshgrad", sb);
    return new meshgrad_comm{std::move(c)};
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

meshgrad_comm_t* meshgrad_comm_create_tcp(
    int rank, int world_size, const char* host, uint16_t base_port) {
  try {
    g_last_error.clear();
    auto c = meshgrad::Communicator::create_tcp(
        rank, world_size, host ? host : "127.0.0.1", base_port);
    return new meshgrad_comm{std::move(c)};
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

meshgrad_comm_t* meshgrad_comm_split(meshgrad_comm_t* comm, int color, int key) {
  if (!comm || !comm->impl) return nullptr;
  try {
    g_last_error.clear();
    auto sub = comm->impl->split(color, key);
    return new meshgrad_comm{std::move(sub)};
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void meshgrad_comm_destroy(meshgrad_comm_t* comm) {
  delete comm;
}

int meshgrad_comm_rank(const meshgrad_comm_t* comm) {
  return (comm && comm->impl) ? comm->impl->rank() : -1;
}

int meshgrad_comm_world_size(const meshgrad_comm_t* comm) {
  return (comm && comm->impl) ? comm->impl->world_size() : -1;
}

int meshgrad_barrier(meshgrad_comm_t* comm) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->barrier();
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_send(
    meshgrad_comm_t* comm, const void* buf, size_t bytes, int dst, uint32_t tag) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->send(buf, bytes, dst, tag);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_recv(meshgrad_comm_t* comm, void* buf, size_t bytes, int src, uint32_t tag) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->recv(buf, bytes, src, tag);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_sendrecv(
    meshgrad_comm_t* comm,
    const void* send_buf,
    size_t send_bytes,
    int dst,
    void* recv_buf,
    size_t recv_bytes,
    int src,
    uint32_t tag) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->sendrecv(send_buf, send_bytes, dst, recv_buf, recv_bytes, src, tag);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_broadcast(meshgrad_comm_t* comm, void* buf, size_t bytes, int root) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->broadcast(buf, bytes, root);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_all_reduce_f32(
    meshgrad_comm_t* comm, float* buf, size_t count, int op, int algo) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->all_reduce(buf, count, to_reduce_op(op), to_algo(algo));
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_all_reduce_f64(
    meshgrad_comm_t* comm, double* buf, size_t count, int op, int algo) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->all_reduce_f64(buf, count, to_reduce_op(op), to_algo(algo));
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_reduce_scatter_f32(
    meshgrad_comm_t* comm,
    const float* send_buf,
    float* recv_buf,
    size_t recv_count,
    int op,
    int algo) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->reduce_scatter(send_buf, recv_buf, recv_count, to_reduce_op(op), to_algo(algo));
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_all_gather(
    meshgrad_comm_t* comm, const void* send_buf, void* recv_buf, size_t send_bytes, int algo) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->all_gather(send_buf, recv_buf, send_bytes, to_algo(algo));
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_all_to_all(
    meshgrad_comm_t* comm, const void* send_buf, void* recv_buf, size_t bytes_per_peer) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->all_to_all(send_buf, recv_buf, bytes_per_peer);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_all_to_all_v(
    meshgrad_comm_t* comm,
    const void* send_buf,
    const size_t* send_counts,
    const size_t* send_displs,
    void* recv_buf,
    const size_t* recv_counts,
    const size_t* recv_displs) {
  if (!comm || !comm->impl) return -1;
  try {
    comm->impl->all_to_all_v(
        send_buf, send_counts, send_displs, recv_buf, recv_counts, recv_displs);
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

void meshgrad_unlink_shm(const char* rendezvous_id) {
  if (rendezvous_id) {
    meshgrad::Communicator::unlink_posix_shm(rendezvous_id);
  }
}

const char* meshgrad_last_error(void) {
  return g_last_error.c_str();
}

} // extern "C"

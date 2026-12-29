#include "meshgrad/miniccl_c.h"
#include "meshgrad/async_checkpointer.hpp"
#include "meshgrad/miniccl.hpp"

#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct meshgrad_comm {
  std::unique_ptr<meshgrad::Communicator> impl;
};

struct meshgrad_ckpt {
  std::unique_ptr<meshgrad::AsyncCheckpointer> impl;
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

meshgrad_ckpt_t* meshgrad_ckpt_create(const char* root_dir, int fsync_enabled) {
  try {
    g_last_error.clear();
    auto impl = std::make_unique<meshgrad::AsyncCheckpointer>(
        root_dir ? root_dir : "./checkpoints", fsync_enabled != 0);
    return new meshgrad_ckpt{std::move(impl)};
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void meshgrad_ckpt_destroy(meshgrad_ckpt_t* ckpt) {
  delete ckpt;
}

int meshgrad_ckpt_save_async(
    meshgrad_ckpt_t* ckpt,
    uint64_t step,
    int rank,
    size_t num_tensors,
    const char* const* names,
    const void* const* ptrs,
    const size_t* num_bytes,
    double* out_stall_ms) {
  if (!ckpt || !ckpt->impl) return -1;
  try {
    std::vector<meshgrad::TensorView> views;
    views.reserve(num_tensors);
    for (size_t i = 0; i < num_tensors; ++i) {
      meshgrad::TensorView tv;
      tv.name = names[i] ? names[i] : ("tensor_" + std::to_string(i));
      tv.dtype = "raw";
      tv.shape = {static_cast<int64_t>(num_bytes[i])};
      tv.data = ptrs[i];
      tv.num_bytes = num_bytes[i];
      views.push_back(std::move(tv));
    }
    auto st = ckpt->impl->save_async(step, rank, views);
    if (out_stall_ms) *out_stall_ms = st.stall_ms;
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_ckpt_wait_all(meshgrad_ckpt_t* ckpt) {
  if (!ckpt || !ckpt->impl) return -1;
  try {
    ckpt->impl->wait_all();
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_ckpt_load_verify(
    const char* root_dir,
    uint64_t step,
    int rank,
    size_t num_tensors,
    const char* const* expected_names,
    void* const* dst_ptrs,
    const size_t* expected_bytes) {
  try {
    g_last_error.clear();
    auto res = meshgrad::AsyncCheckpointer::load_and_verify(
        root_dir ? root_dir : "./checkpoints", step, rank, true);
    if (!res.ok) {
      g_last_error = res.error_message;
      return -1;
    }
    std::unordered_map<std::string, const meshgrad::LoadedTensor*> by_name;
    for (const auto& t : res.tensors) by_name[t.name] = &t;

    for (size_t i = 0; i < num_tensors; ++i) {
      const std::string key = expected_names[i] ? expected_names[i] : "";
      auto it = by_name.find(key);
      if (it == by_name.end()) {
        g_last_error = "Missing tensor in checkpoint: " + key;
        return -2;
      }
      if (it->second->bytes.size() != expected_bytes[i]) {
        g_last_error = "Byte size mismatch for tensor: " + key;
        return -3;
      }
      if (expected_bytes[i] > 0) {
        std::memcpy(dst_ptrs[i], it->second->bytes.data(), expected_bytes[i]);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

int meshgrad_ckpt_find_latest(const char* root_dir, uint64_t* out_step) {
  if (!out_step) return -1;
  try {
    uint64_t s = 0;
    bool found = meshgrad::AsyncCheckpointer::find_latest_committed_step(
        root_dir ? root_dir : "./checkpoints", s);
    if (!found) return 0;
    *out_step = s;
    return 1;
  } catch (const std::exception& e) {
    return set_error(e);
  }
}

uint32_t meshgrad_crc32(const void* data, size_t len) {
  return meshgrad::crc32_ieee(data, len);
}

const char* meshgrad_last_error(void) {
  return g_last_error.c_str();
}

} // extern "C"

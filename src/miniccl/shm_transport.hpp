#pragma once

#include "meshgrad/miniccl.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace meshgrad {

/// Internal abstract inter-rank transport interface.
class Transport {
 public:
  virtual ~Transport() = default;

  [[nodiscard]] virtual int rank() const noexcept = 0;
  [[nodiscard]] virtual int world_size() const noexcept = 0;
  [[nodiscard]] virtual TransportKind kind() const noexcept = 0;

  virtual void barrier() = 0;
  virtual void send(const void* buf, size_t bytes, int dst, uint32_t tag) = 0;
  virtual void recv(void* buf, size_t bytes, int src, uint32_t tag) = 0;
  virtual void sendrecv(
      const void* send_buf,
      size_t send_bytes,
      int dst,
      void* recv_buf,
      size_t recv_bytes,
      int src,
      uint32_t tag) = 0;

  /// Optional helper for InProcess split coordination.
  virtual std::shared_ptr<Transport> create_sub_transport(
      int new_rank,
      int new_world_size,
      const std::string& sub_id,
      int color,
      uint64_t split_seq,
      size_t slot_bytes) = 0;
};

/// Create `world_size` InProcess transports backed by a shared lock-free arena.
std::vector<std::shared_ptr<Transport>> make_in_process_transports(
    int world_size, size_t slot_bytes);

/// Create one POSIX SHM transport (`shm_open` + `mmap`) for `(rank, world_size)`.
std::shared_ptr<Transport> make_posix_shm_transport(
    int rank, int world_size, const std::string& rendezvous_id, size_t slot_bytes);

/// Create one full-duplex POSIX TCP socket transport for `(rank, world_size)`.
std::shared_ptr<Transport> make_tcp_transport(
    int rank, int world_size, const std::string& host, uint16_t base_port);

/// Unlink a POSIX SHM object derived from `rendezvous_id`.
void unlink_posix_shm_by_id(const std::string& rendezvous_id);

/// Derive a short, valid POSIX SHM name (<= 24 chars, starts with '/') from `rendezvous_id`.
std::string derive_shm_name(const std::string& rendezvous_id);

} // namespace meshgrad

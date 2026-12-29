#include "shm_transport.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace meshgrad {

namespace {

// 128B alignment avoids false sharing on both 64B Intel Xeon adjacent-line prefetch pairs
// and 128B Apple Silicon L1/L2 cache lines.
constexpr size_t kCacheLine = 128;
constexpr uint32_t kNumSlots = 2;
constexpr int kMaxWorldSize = 4096;
constexpr uint64_t kArenaReadyMagic = 0x4D45534847524144ULL; // "MESHGRAD"

inline void cpu_pause() noexcept {
#if defined(__aarch64__) || defined(__arm64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
  asm volatile("pause" ::: "memory");
#endif
}

inline void backoff(uint64_t spins) noexcept {
  if (spins < 128) {
    cpu_pause();
  } else if (spins < 1024) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::microseconds(10));
  }
}

inline size_t checked_add(size_t a, size_t b, const char* what) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error(std::string("miniccl: integer overflow in ") + what);
  }
  return a + b;
}

inline size_t checked_mul(size_t a, size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string("miniccl: integer overflow in ") + what);
  }
  return a * b;
}

inline size_t align_up(size_t value, size_t alignment) {
  return checked_add(value, alignment - 1, "align_up") & ~(alignment - 1);
}

uint64_t fnv1a_64(const std::string& s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

// ---------------------------------------------------------------------------
// Shared-memory / In-process Lock-Free SPSC Arena Layout
// ---------------------------------------------------------------------------
struct alignas(kCacheLine) ArenaHeader {
  std::atomic<uint64_t> magic{0};
  uint32_t world_size = 0;
  uint32_t num_slots = kNumSlots;
  uint64_t slot_bytes = 0;
  uint64_t channels_offset = 0;
  uint64_t data_offset = 0;

  alignas(kCacheLine) std::atomic<uint32_t> joined_count{0};
  alignas(kCacheLine) std::atomic<uint32_t> barrier_arrived{0};
  alignas(kCacheLine) std::atomic<uint64_t> barrier_epoch{0};
  alignas(kCacheLine) std::atomic<uint32_t> split_counter{0};
};

struct alignas(kCacheLine) SlotMeta {
  uint64_t bytes = 0;
  uint32_t tag = 0;
  uint32_t reserved = 0;
};

struct alignas(kCacheLine) SpscChannel {
  alignas(kCacheLine) std::atomic<uint64_t> head{0}; // Producer-written, consumer-read
  alignas(kCacheLine) std::atomic<uint64_t> tail{0}; // Consumer-written, producer-read
  SlotMeta meta[kNumSlots];
};

struct ArenaLayout {
  size_t channels_offset = 0;
  size_t data_offset = 0;
  size_t slot_stride = 0;
  size_t total_bytes = 0;
};

ArenaLayout compute_arena_layout(int world_size, size_t slot_bytes) {
  if (world_size <= 0 || world_size > kMaxWorldSize) {
    throw std::invalid_argument("miniccl: world_size out of supported range [1, 4096]");
  }
  const size_t n = static_cast<size_t>(world_size);
  const size_t num_channels = checked_mul(n, n, "num_channels");
  ArenaLayout layout;
  layout.slot_stride = align_up(std::max<size_t>(slot_bytes, 4096), kCacheLine);
  layout.channels_offset = align_up(sizeof(ArenaHeader), kCacheLine);
  const size_t channels_bytes = checked_mul(num_channels, sizeof(SpscChannel), "channels_bytes");
  layout.data_offset =
      align_up(checked_add(layout.channels_offset, channels_bytes, "data_offset"), kCacheLine);
  const size_t total_slots = checked_mul(num_channels, kNumSlots, "total_slots");
  const size_t payload_bytes = checked_mul(total_slots, layout.slot_stride, "payload_bytes");
  layout.total_bytes = checked_add(layout.data_offset, payload_bytes, "total_bytes");
  if (layout.total_bytes > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
    throw std::overflow_error("miniccl: arena total_bytes exceeds off_t capacity");
  }
  return layout;
}

void initialize_arena_memory(
    uint8_t* base, int world_size, const ArenaLayout& layout, bool already_zeroed_shm = false) {
  ArenaHeader* hdr = nullptr;
  if (already_zeroed_shm) {
    // Fresh O_CREAT|O_EXCL + ftruncate POSIX SHM is guaranteed zero-filled by POSIX.
    // Avoid non-atomic writes to hdr->magic while peers may already be polling magic.load(acquire).
    hdr = reinterpret_cast<ArenaHeader*>(base);
    hdr->world_size = static_cast<uint32_t>(world_size);
    hdr->num_slots = kNumSlots;
    hdr->slot_bytes = layout.slot_stride;
    hdr->channels_offset = layout.channels_offset;
    hdr->data_offset = layout.data_offset;
  } else {
    hdr = new (base) ArenaHeader();
    hdr->world_size = static_cast<uint32_t>(world_size);
    hdr->num_slots = kNumSlots;
    hdr->slot_bytes = layout.slot_stride;
    hdr->channels_offset = layout.channels_offset;
    hdr->data_offset = layout.data_offset;

    const size_t num_channels = static_cast<size_t>(world_size) * static_cast<size_t>(world_size);
    auto* channels = reinterpret_cast<SpscChannel*>(base + layout.channels_offset);
    for (size_t i = 0; i < num_channels; ++i) {
      new (&channels[i]) SpscChannel();
    }
  }
  // Release store publishes all initialized metadata and channels to joining ranks.
  hdr->magic.store(kArenaReadyMagic, std::memory_order_release);
}

// Backing buffer owner for InProcess arenas + sub-arena registry for split().
struct InProcessArena {
  std::unique_ptr<uint8_t[], decltype(&std::free)> storage{nullptr, &std::free};
  size_t total_bytes = 0;
  int world_size = 0;
  ArenaLayout layout{};
  std::mutex split_mu;
  std::map<std::pair<uint64_t, int>, std::shared_ptr<InProcessArena>> sub_arenas;

  static std::shared_ptr<InProcessArena> create(int world_size, size_t slot_bytes) {
    auto arena = std::make_shared<InProcessArena>();
    arena->world_size = world_size;
    arena->layout = compute_arena_layout(world_size, slot_bytes);
    arena->total_bytes = arena->layout.total_bytes;

    void* ptr = nullptr;
    if (posix_memalign(&ptr, kCacheLine, arena->total_bytes) != 0 || ptr == nullptr) {
      throw std::bad_alloc();
    }
    std::memset(ptr, 0, arena->total_bytes);
    arena->storage.reset(static_cast<uint8_t*>(ptr));
    initialize_arena_memory(arena->storage.get(), world_size, arena->layout);
    return arena;
  }

  std::shared_ptr<InProcessArena> get_or_create_sub(
      uint64_t split_seq, int color, int sub_world_size, size_t slot_bytes) {
    std::lock_guard<std::mutex> lock(split_mu);
    auto key = std::make_pair(split_seq, color);
    auto it = sub_arenas.find(key);
    if (it != sub_arenas.end()) {
      return it->second;
    }
    auto sub = create(sub_world_size, slot_bytes);
    sub_arenas.emplace(key, sub);
    return sub;
  }
};

// ---------------------------------------------------------------------------
// Shared Ring-Buffer Transport (backs both InProcess and PosixShm)
// ---------------------------------------------------------------------------
class RingArenaTransport final : public Transport {
 public:
  // InProcess constructor
  RingArenaTransport(int rank, int world_size, std::shared_ptr<InProcessArena> arena)
      : rank_(rank),
        world_size_(world_size),
        kind_(TransportKind::InProcess),
        inproc_arena_(std::move(arena)),
        base_(inproc_arena_->storage.get()),
        mapped_bytes_(inproc_arena_->total_bytes),
        layout_(inproc_arena_->layout),
        tx_seq_(static_cast<size_t>(world_size), 0),
        rx_seq_(static_cast<size_t>(world_size), 0) {}

  // PosixShm constructor
  RingArenaTransport(
      int rank,
      int world_size,
      std::string shm_name,
      uint8_t* mapped_base,
      size_t mapped_bytes,
      ArenaLayout layout)
      : rank_(rank),
        world_size_(world_size),
        kind_(TransportKind::PosixShm),
        shm_name_(std::move(shm_name)),
        base_(mapped_base),
        mapped_bytes_(mapped_bytes),
        layout_(layout),
        tx_seq_(static_cast<size_t>(world_size), 0),
        rx_seq_(static_cast<size_t>(world_size), 0) {}

  ~RingArenaTransport() override {
    if (kind_ == TransportKind::PosixShm && base_ != nullptr) {
      munmap(base_, mapped_bytes_);
      base_ = nullptr;
    }
  }

  int rank() const noexcept override { return rank_; }
  int world_size() const noexcept override { return world_size_; }
  TransportKind kind() const noexcept override { return kind_; }

  void barrier() override {
    if (world_size_ <= 1) return;
    auto* hdr = header();
    const uint64_t next_epoch = local_barrier_epoch_ + 1;
    const uint32_t arrived = hdr->barrier_arrived.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (arrived == static_cast<uint32_t>(world_size_)) {
      hdr->barrier_arrived.store(0, std::memory_order_relaxed);
      hdr->barrier_epoch.store(next_epoch, std::memory_order_release);
    } else {
      uint64_t spins = 0;
      while (hdr->barrier_epoch.load(std::memory_order_acquire) < next_epoch) {
        backoff(spins++);
      }
    }
    local_barrier_epoch_ = next_epoch;
  }

  void send(const void* buf, size_t bytes, int dst, uint32_t tag) override {
    if (bytes == 0) return;
    validate_peer(dst);
    if (dst == rank_) {
      throw std::invalid_argument("miniccl: blocking send() to self would deadlock; use sendrecv()");
    }
    if (buf == nullptr) {
      throw std::invalid_argument("miniccl: send() buffer is null for non-zero bytes");
    }
    const auto* src_ptr = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    uint64_t spins = 0;
    while (sent < bytes) {
      if (try_push_chunk(dst, src_ptr + sent, bytes - sent, tag, sent)) {
        spins = 0;
      } else {
        backoff(spins++);
      }
    }
  }

  void recv(void* buf, size_t bytes, int src, uint32_t tag) override {
    if (bytes == 0) return;
    validate_peer(src);
    if (src == rank_) {
      throw std::invalid_argument("miniccl: blocking recv() from self would deadlock; use sendrecv()");
    }
    if (buf == nullptr) {
      throw std::invalid_argument("miniccl: recv() buffer is null for non-zero bytes");
    }
    auto* dst_ptr = static_cast<uint8_t*>(buf);
    size_t recvd = 0;
    uint64_t spins = 0;
    while (recvd < bytes) {
      if (try_pop_chunk(src, dst_ptr + recvd, bytes - recvd, tag, recvd)) {
        spins = 0;
      } else {
        backoff(spins++);
      }
    }
  }

  void sendrecv(
      const void* send_buf,
      size_t send_bytes,
      int dst,
      void* recv_buf,
      size_t recv_bytes,
      int src,
      uint32_t tag) override {
    if (send_bytes > 0) {
      validate_peer(dst);
      if (send_buf == nullptr) {
        throw std::invalid_argument("miniccl: sendrecv() send_buf is null for non-zero send_bytes");
      }
    }
    if (recv_bytes > 0) {
      validate_peer(src);
      if (recv_buf == nullptr) {
        throw std::invalid_argument("miniccl: sendrecv() recv_buf is null for non-zero recv_bytes");
      }
    }

    if ((send_bytes > 0 && dst == rank_) || (recv_bytes > 0 && src == rank_)) {
      if (!(send_bytes > 0 && recv_bytes > 0 && dst == rank_ && src == rank_)) {
        throw std::invalid_argument(
            "miniccl: single-sided self sendrecv would deadlock");
      }
      if (send_bytes != recv_bytes) {
        throw std::invalid_argument("miniccl: self sendrecv size mismatch");
      }
      std::memmove(recv_buf, send_buf, send_bytes);
      return;
    }

    const auto* s_ptr = static_cast<const uint8_t*>(send_buf);
    auto* r_ptr = static_cast<uint8_t*>(recv_buf);
    size_t sent = 0;
    size_t recvd = 0;
    uint64_t spins = 0;

    // Interleaved non-blocking progress guarantees zero deadlocks even when
    // payload size >> (kNumSlots * slot_bytes) and peers exchange simultaneously.
    while (sent < send_bytes || recvd < recv_bytes) {
      bool progressed = false;
      if (sent < send_bytes) {
        if (try_push_chunk(dst, s_ptr + sent, send_bytes - sent, tag, sent)) {
          progressed = true;
        }
      }
      if (recvd < recv_bytes) {
        if (try_pop_chunk(src, r_ptr + recvd, recv_bytes - recvd, tag, recvd)) {
          progressed = true;
        }
      }
      if (progressed) {
        spins = 0;
      } else {
        backoff(spins++);
      }
    }
  }

  std::shared_ptr<Transport> create_sub_transport(
      int new_rank,
      int new_world_size,
      const std::string& sub_id,
      int color,
      uint64_t split_seq,
      size_t slot_bytes) override {
    if (kind_ == TransportKind::InProcess) {
      auto sub_arena =
          inproc_arena_->get_or_create_sub(split_seq, color, new_world_size, slot_bytes);
      return std::make_shared<RingArenaTransport>(new_rank, new_world_size, std::move(sub_arena));
    }
    return make_posix_shm_transport(new_rank, new_world_size, sub_id, slot_bytes);
  }

 private:
  ArenaHeader* header() noexcept { return reinterpret_cast<ArenaHeader*>(base_); }

  size_t channel_index(int src, int dst) const noexcept {
    return static_cast<size_t>(src) * static_cast<size_t>(world_size_) + static_cast<size_t>(dst);
  }

  SpscChannel* channel(int src, int dst) noexcept {
    auto* channels = reinterpret_cast<SpscChannel*>(base_ + layout_.channels_offset);
    return &channels[channel_index(src, dst)];
  }

  uint8_t* slot_data(int src, int dst, uint32_t slot_idx) noexcept {
    const size_t idx = channel_index(src, dst) * kNumSlots + static_cast<size_t>(slot_idx);
    return base_ + layout_.data_offset + idx * layout_.slot_stride;
  }

  void validate_peer(int peer) const {
    if (peer < 0 || peer >= world_size_) {
      throw std::out_of_range("miniccl: peer rank out of bounds");
    }
  }

  bool try_push_chunk(
      int dst, const uint8_t* src_ptr, size_t remaining, uint32_t tag, size_t& sent_accum) {
    SpscChannel* ch = channel(rank_, dst);
    const uint64_t seq = tx_seq_[static_cast<size_t>(dst)];
    const uint64_t tail = ch->tail.load(std::memory_order_acquire);
    if (seq - tail >= kNumSlots) {
      return false;
    }
    const uint32_t slot_idx = static_cast<uint32_t>(seq % kNumSlots);
    const size_t chunk = std::min(remaining, layout_.slot_stride);
    ch->meta[slot_idx].bytes = chunk;
    ch->meta[slot_idx].tag = tag;
    std::memcpy(slot_data(rank_, dst, slot_idx), src_ptr, chunk);
    ch->head.store(seq + 1, std::memory_order_release);
    tx_seq_[static_cast<size_t>(dst)] = seq + 1;
    sent_accum += chunk;
    return true;
  }

  bool try_pop_chunk(
      int src, uint8_t* dst_ptr, size_t remaining, uint32_t expected_tag, size_t& recvd_accum) {
    SpscChannel* ch = channel(src, rank_);
    const uint64_t seq = rx_seq_[static_cast<size_t>(src)];
    const uint64_t head = ch->head.load(std::memory_order_acquire);
    if (head <= seq) {
      return false;
    }
    const uint32_t slot_idx = static_cast<uint32_t>(seq % kNumSlots);
    const uint64_t chunk = ch->meta[slot_idx].bytes;
    const uint32_t got_tag = ch->meta[slot_idx].tag;
    if (got_tag != expected_tag) {
      throw std::runtime_error(
          "miniccl: tag mismatch on channel (" + std::to_string(src) + "->" +
          std::to_string(rank_) + "): expected " + std::to_string(expected_tag) + ", got " +
          std::to_string(got_tag));
    }
    if (chunk > remaining) {
      throw std::runtime_error("miniccl: received chunk exceeds destination buffer capacity");
    }
    std::memcpy(dst_ptr, slot_data(src, rank_, slot_idx), chunk);
    ch->tail.store(seq + 1, std::memory_order_release);
    rx_seq_[static_cast<size_t>(src)] = seq + 1;
    recvd_accum += chunk;
    return true;
  }

  int rank_ = 0;
  int world_size_ = 1;
  TransportKind kind_ = TransportKind::InProcess;
  std::shared_ptr<InProcessArena> inproc_arena_;
  std::string shm_name_;
  uint8_t* base_ = nullptr;
  size_t mapped_bytes_ = 0;
  ArenaLayout layout_{};
  uint64_t local_barrier_epoch_ = 0;
  std::vector<uint64_t> tx_seq_;
  std::vector<uint64_t> rx_seq_;
};

// ---------------------------------------------------------------------------
// Full-Duplex POSIX TCP Transport (multi-node / socket fallback)
// ---------------------------------------------------------------------------
void set_socket_nonblocking(int fd, bool nonblocking) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    throw std::runtime_error("miniccl tcp: fcntl(F_GETFL) failed");
  }
  if (nonblocking) {
    flags |= O_NONBLOCK;
  } else {
    flags &= ~O_NONBLOCK;
  }
  if (fcntl(fd, F_SETFL, flags) < 0) {
    throw std::runtime_error("miniccl tcp: fcntl(F_SETFL) failed");
  }
}

void set_tcp_nodelay(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

void write_all_blocking(int fd, const void* buf, size_t n) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t written = 0;
#ifdef MSG_NOSIGNAL
  constexpr int kFlags = MSG_NOSIGNAL;
#else
  constexpr int kFlags = 0;
#endif
  while (written < n) {
    ssize_t rc = ::send(fd, p + written, n - written, kFlags);
    if (rc < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("miniccl tcp: send failed: " + std::string(std::strerror(errno)));
    }
    written += static_cast<size_t>(rc);
  }
}

void read_all_blocking(int fd, void* buf, size_t n) {
  auto* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < n) {
    ssize_t rc = ::recv(fd, p + got, n - got, 0);
    if (rc < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("miniccl tcp: recv failed: " + std::string(std::strerror(errno)));
    }
    if (rc == 0) {
      throw std::runtime_error("miniccl tcp: peer closed connection unexpectedly");
    }
    got += static_cast<size_t>(rc);
  }
}

class TcpMeshTransport final : public Transport {
 public:
  TcpMeshTransport(int rank, int world_size, std::string host, uint16_t base_port)
      : rank_(rank),
        world_size_(world_size),
        host_(std::move(host)),
        base_port_(base_port),
        peer_fds_(static_cast<size_t>(world_size), -1) {
    if (world_size_ <= 1) return;
    if (static_cast<uint32_t>(base_port_) + static_cast<uint32_t>(world_size_) > 65535U) {
      throw std::invalid_argument("miniccl tcp: base_port + world_size exceeds 65535");
    }
    try {
      establish_mesh();
    } catch (...) {
      close_all_peers();
      throw;
    }
  }

  ~TcpMeshTransport() override { close_all_peers(); }

  int rank() const noexcept override { return rank_; }
  int world_size() const noexcept override { return world_size_; }
  TransportKind kind() const noexcept override { return TransportKind::Tcp; }

  void barrier() override {
    if (world_size_ <= 1) return;
    // Dissemination barrier: ceil(log2(N)) rounds of 1-byte sendrecv
    uint8_t s = 1;
    uint8_t r = 0;
    for (int dist = 1; dist < world_size_; dist <<= 1) {
      const int dst = (rank_ + dist) % world_size_;
      const int src = (rank_ - dist % world_size_ + world_size_) % world_size_;
      sendrecv(&s, 1, dst, &r, 1, src, 0xBADD0000U);
    }
  }

  void send(const void* buf, size_t bytes, int dst, uint32_t tag) override {
    if (bytes == 0) return;
    validate_peer(dst);
    if (dst == rank_) {
      throw std::invalid_argument("miniccl tcp: blocking send() to self would deadlock");
    }
    sendrecv(buf, bytes, dst, nullptr, 0, rank_, tag);
  }

  void recv(void* buf, size_t bytes, int src, uint32_t tag) override {
    if (bytes == 0) return;
    validate_peer(src);
    if (src == rank_) {
      throw std::invalid_argument("miniccl tcp: blocking recv() from self would deadlock");
    }
    sendrecv(nullptr, 0, rank_, buf, bytes, src, tag);
  }

  void sendrecv(
      const void* send_buf,
      size_t send_bytes,
      int dst,
      void* recv_buf,
      size_t recv_bytes,
      int src,
      uint32_t /*tag*/) override {
    if (send_bytes > 0) {
      validate_peer(dst);
      if (send_buf == nullptr) {
        throw std::invalid_argument("miniccl tcp: send_buf is null for non-zero send_bytes");
      }
    }
    if (recv_bytes > 0) {
      validate_peer(src);
      if (recv_buf == nullptr) {
        throw std::invalid_argument("miniccl tcp: recv_buf is null for non-zero recv_bytes");
      }
    }

    if ((send_bytes > 0 && dst == rank_) || (recv_bytes > 0 && src == rank_)) {
      if (!(send_bytes > 0 && recv_bytes > 0 && dst == rank_ && src == rank_)) {
        throw std::invalid_argument("miniccl tcp: single-sided self sendrecv would deadlock");
      }
      if (send_bytes != recv_bytes) {
        throw std::invalid_argument("miniccl tcp: self sendrecv size mismatch");
      }
      std::memmove(recv_buf, send_buf, send_bytes);
      return;
    }

    const int tx_fd = (send_bytes > 0) ? peer_fds_[static_cast<size_t>(dst)] : -1;
    const int rx_fd = (recv_bytes > 0) ? peer_fds_[static_cast<size_t>(src)] : -1;

    const auto* s_ptr = static_cast<const uint8_t*>(send_buf);
    auto* r_ptr = static_cast<uint8_t*>(recv_buf);
    size_t sent = 0;
    size_t recvd = 0;

#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif

    while (sent < send_bytes || recvd < recv_bytes) {
      struct pollfd pfds[2];
      int nfds = 0;
      if (tx_fd == rx_fd && tx_fd >= 0) {
        pfds[0].fd = tx_fd;
        pfds[0].events = static_cast<short>((sent < send_bytes ? POLLOUT : 0) |
                                            (recvd < recv_bytes ? POLLIN : 0));
        pfds[0].revents = 0;
        nfds = 1;
      } else {
        if (sent < send_bytes) {
          pfds[nfds].fd = tx_fd;
          pfds[nfds].events = POLLOUT;
          pfds[nfds].revents = 0;
          ++nfds;
        }
        if (recvd < recv_bytes) {
          pfds[nfds].fd = rx_fd;
          pfds[nfds].events = POLLIN;
          pfds[nfds].revents = 0;
          ++nfds;
        }
      }

      int ready = ::poll(pfds, static_cast<nfds_t>(nfds), 5000);
      if (ready < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("miniccl tcp: poll failed");
      }
      for (int i = 0; i < nfds; ++i) {
        if ((pfds[i].revents & (POLLERR | POLLNVAL)) != 0) {
          throw std::runtime_error("miniccl tcp: socket error (POLLERR/POLLNVAL) during sendrecv");
        }
      }

      if (sent < send_bytes) {
        ssize_t rc = ::send(tx_fd, s_ptr + sent, send_bytes - sent, kSendFlags);
        if (rc > 0) {
          sent += static_cast<size_t>(rc);
        } else if (rc < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          throw std::runtime_error("miniccl tcp: send error: " + std::string(std::strerror(errno)));
        }
      }
      if (recvd < recv_bytes) {
        ssize_t rc = ::recv(rx_fd, r_ptr + recvd, recv_bytes - recvd, 0);
        if (rc > 0) {
          recvd += static_cast<size_t>(rc);
        } else if (rc == 0) {
          throw std::runtime_error("miniccl tcp: peer closed connection during sendrecv");
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          throw std::runtime_error("miniccl tcp: recv error: " + std::string(std::strerror(errno)));
        }
      }
    }
  }

  std::shared_ptr<Transport> create_sub_transport(
      int new_rank,
      int new_world_size,
      const std::string& sub_id,
      int /*color*/,
      uint64_t /*split_seq*/,
      size_t /*slot_bytes*/) override {
    // Hash sub_id into the unprivileged ephemeral port range [20000, 60000 - stride)
    // aligned to max(world_size, 32) so disjoint sub-communicators never collide or wrap < 1024.
    const uint32_t stride = static_cast<uint32_t>(std::max(world_size_, 32));
    const uint32_t num_buckets = (60000U - 20000U) / stride;
    const uint32_t bucket = static_cast<uint32_t>(fnv1a_64(sub_id) % num_buckets);
    const uint16_t sub_port = static_cast<uint16_t>(20000U + bucket * stride);
    return make_tcp_transport(new_rank, new_world_size, host_, sub_port);
  }

 private:
  void validate_peer(int peer) const {
    if (peer < 0 || peer >= world_size_) {
      throw std::out_of_range("miniccl tcp: peer rank out of bounds");
    }
  }

  void close_all_peers() noexcept {
    for (int& fd : peer_fds_) {
      if (fd >= 0) {
        ::close(fd);
        fd = -1;
      }
    }
  }

  static void configure_peer_socket(int fd) {
    set_tcp_nodelay(fd);
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  }

  void establish_mesh() {
    // 1. Bind and listen on base_port_ + rank_ so all peers j > rank_ can connect.
    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
      throw std::runtime_error("miniccl tcp: socket() failed");
    }
    int one = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_REUSEPORT
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(base_port_ + rank_));
    if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
      ::close(listen_fd);
      throw std::invalid_argument("miniccl tcp: invalid IPv4 host " + host_);
    }

    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      ::close(listen_fd);
      throw std::runtime_error("miniccl tcp: bind() failed: " + std::string(std::strerror(errno)));
    }
    if (::listen(listen_fd, world_size_) < 0) {
      ::close(listen_fd);
      throw std::runtime_error("miniccl tcp: listen() failed");
    }

    // 2. Connect concurrently (in helper thread) to all peers p < rank_ while
    //    accepting connections from all peers p > rank_. This breaks bind/accept cycles.
    std::exception_ptr connect_err;
    std::thread connector([&]() {
      try {
        for (int peer = 0; peer < rank_; ++peer) {
          sockaddr_in paddr{};
          paddr.sin_family = AF_INET;
          paddr.sin_port = htons(static_cast<uint16_t>(base_port_ + peer));
          inet_pton(AF_INET, host_.c_str(), &paddr.sin_addr);

          int fd = -1;
          for (int attempt = 0; attempt < 400; ++attempt) {
            fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) throw std::runtime_error("miniccl tcp: client socket() failed");
            if (::connect(fd, reinterpret_cast<sockaddr*>(&paddr), sizeof(paddr)) == 0) {
              break;
            }
            ::close(fd);
            fd = -1;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          if (fd < 0) {
            throw std::runtime_error(
                "miniccl tcp: timed out connecting to rank " + std::to_string(peer));
          }
          configure_peer_socket(fd);
          int32_t my_id = rank_;
          write_all_blocking(fd, &my_id, sizeof(my_id));
          set_socket_nonblocking(fd, true);
          peer_fds_[static_cast<size_t>(peer)] = fd;
        }
      } catch (...) {
        connect_err = std::current_exception();
      }
    });

    try {
      const int expected_accepts = world_size_ - 1 - rank_;
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
      for (int i = 0; i < expected_accepts; ++i) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          throw std::runtime_error("miniccl tcp: timed out waiting for peer accept()");
        }
        const int remain_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        int ready = ::poll(&pfd, 1, std::max(1, remain_ms));
        if (ready < 0) {
          if (errno == EINTR) {
            --i;
            continue;
          }
          throw std::runtime_error("miniccl tcp: poll(listen_fd) failed");
        }
        if (ready == 0) {
          throw std::runtime_error("miniccl tcp: timed out waiting for peer accept()");
        }

        int cfd = ::accept(listen_fd, nullptr, nullptr);
        if (cfd < 0) {
          if (errno == EINTR) {
            --i;
            continue;
          }
          throw std::runtime_error("miniccl tcp: accept() failed");
        }
        configure_peer_socket(cfd);
        int32_t peer_id = -1;
        try {
          read_all_blocking(cfd, &peer_id, sizeof(peer_id));
        } catch (...) {
          ::close(cfd);
          throw;
        }
        if (peer_id <= rank_ || peer_id >= world_size_ ||
            peer_fds_[static_cast<size_t>(peer_id)] >= 0) {
          ::close(cfd);
          throw std::runtime_error("miniccl tcp: unexpected or duplicate peer_id during handshake");
        }
        set_socket_nonblocking(cfd, true);
        peer_fds_[static_cast<size_t>(peer_id)] = cfd;
      }
    } catch (...) {
      connector.join();
      ::close(listen_fd);
      throw;
    }

    connector.join();
    ::close(listen_fd);
    if (connect_err) {
      std::rethrow_exception(connect_err);
    }
  }

  int rank_ = 0;
  int world_size_ = 1;
  std::string host_;
  uint16_t base_port_ = 29500;
  std::vector<int> peer_fds_;
};

} // namespace

std::string derive_shm_name(const std::string& rendezvous_id) {
  const uint64_t h = fnv1a_64(rendezvous_id);
  std::ostringstream oss;
  // macOS PSHMNAMLEN is 31 chars including leading '/'; "/mg_" + 16 hex = 20 chars.
  oss << "/mg_" << std::hex << std::setfill('0') << std::setw(16) << h;
  return oss.str();
}

void unlink_posix_shm_by_id(const std::string& rendezvous_id) {
  const std::string name = derive_shm_name(rendezvous_id);
  ::shm_unlink(name.c_str());
}

std::vector<std::shared_ptr<Transport>> make_in_process_transports(
    int world_size, size_t slot_bytes) {
  if (world_size <= 0) {
    throw std::invalid_argument("miniccl: world_size must be >= 1");
  }
  auto arena = InProcessArena::create(world_size, slot_bytes);
  std::vector<std::shared_ptr<Transport>> out;
  out.reserve(static_cast<size_t>(world_size));
  for (int r = 0; r < world_size; ++r) {
    out.push_back(std::make_shared<RingArenaTransport>(r, world_size, arena));
  }
  return out;
}

std::shared_ptr<Transport> make_posix_shm_transport(
    int rank, int world_size, const std::string& rendezvous_id, size_t slot_bytes) {
  if (world_size <= 0 || rank < 0 || rank >= world_size) {
    throw std::invalid_argument("miniccl: invalid rank or world_size");
  }
  if (world_size == 1) {
    return make_in_process_transports(1, slot_bytes)[0];
  }

  const std::string shm_name = derive_shm_name(rendezvous_id);
  const ArenaLayout layout = compute_arena_layout(world_size, slot_bytes);

  int fd = -1;
  if (rank == 0) {
    // Rank 0 creates and initializes the POSIX SHM segment.
    ::shm_unlink(shm_name.c_str());
    fd = ::shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
      throw std::runtime_error(
          "miniccl shm: rank 0 shm_open(" + shm_name + ") failed: " + std::strerror(errno));
    }
    if (::ftruncate(fd, static_cast<off_t>(layout.total_bytes)) != 0) {
      ::close(fd);
      ::shm_unlink(shm_name.c_str());
      throw std::runtime_error(
          "miniccl shm: ftruncate(" + std::to_string(layout.total_bytes) +
          ") failed: " + std::strerror(errno));
    }
  } else {
    // Non-zero ranks wait until rank 0 creates and resizes the segment.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (true) {
      fd = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
      if (fd >= 0) {
        struct stat st{};
        if (::fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= layout.total_bytes) {
          break;
        }
        ::close(fd);
        fd = -1;
      }
      if (std::chrono::steady_clock::now() > deadline) {
        throw std::runtime_error(
            "miniccl shm: rank " + std::to_string(rank) +
            " timed out waiting for SHM segment " + shm_name);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }

  void* mapped = ::mmap(nullptr, layout.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) {
    if (rank == 0) ::shm_unlink(shm_name.c_str());
    throw std::runtime_error("miniccl shm: mmap failed: " + std::string(std::strerror(errno)));
  }

  auto* base = static_cast<uint8_t*>(mapped);
  auto* hdr = reinterpret_cast<ArenaHeader*>(base);

  if (rank == 0) {
    // Fresh POSIX SHM segment after O_CREAT|O_EXCL + ftruncate is guaranteed zero-filled;
    // avoid non-atomic memset over hdr->magic while peers may already be polling magic.load(acquire).
    initialize_arena_memory(base, world_size, layout, /*already_zeroed_shm=*/true);
  } else {
    uint64_t spins = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (hdr->magic.load(std::memory_order_acquire) != kArenaReadyMagic) {
      if (std::chrono::steady_clock::now() > deadline) {
        ::munmap(base, layout.total_bytes);
        throw std::runtime_error("miniccl shm: timed out waiting for arena initialization");
      }
      backoff(spins++);
    }
    if (hdr->world_size != static_cast<uint32_t>(world_size) ||
        hdr->slot_bytes != layout.slot_stride) {
      ::munmap(base, layout.total_bytes);
      throw std::runtime_error(
          "miniccl shm: mismatched world_size or slot_bytes between ranks on " + shm_name);
    }
  }

  // Wait for all ranks to attach to the SHM mapping, then rank 0 unlinks the
  // name immediately so the OS guarantees zero leaked SHM objects even on SIGKILL!
  hdr->joined_count.fetch_add(1, std::memory_order_acq_rel);
  {
    uint64_t spins = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (hdr->joined_count.load(std::memory_order_acquire) < static_cast<uint32_t>(world_size)) {
      if (std::chrono::steady_clock::now() > deadline) {
        ::munmap(base, layout.total_bytes);
        if (rank == 0) ::shm_unlink(shm_name.c_str());
        throw std::runtime_error("miniccl shm: timed out waiting for all ranks to join");
      }
      backoff(spins++);
    }
  }

  auto transport =
      std::make_shared<RingArenaTransport>(rank, world_size, shm_name, base, layout.total_bytes, layout);
  transport->barrier();
  if (rank == 0) {
    // Safe on POSIX/macOS: all ranks hold open mmap references; unlinking removes
    // the directory entry while preserving shared backing memory until exit/munmap.
    ::shm_unlink(shm_name.c_str());
  }
  transport->barrier();
  return transport;
}

std::shared_ptr<Transport> make_tcp_transport(
    int rank, int world_size, const std::string& host, uint16_t base_port) {
  if (world_size <= 0 || rank < 0 || rank >= world_size) {
    throw std::invalid_argument("miniccl tcp: invalid rank or world_size");
  }
  return std::make_shared<TcpMeshTransport>(rank, world_size, host, base_port);
}

} // namespace meshgrad

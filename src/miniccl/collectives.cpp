#include "meshgrad/miniccl.hpp"
#include "shm_transport.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace meshgrad {

namespace {

constexpr uint32_t kTagRingRs = 0x1001U;
constexpr uint32_t kTagRingAg = 0x1002U;
constexpr uint32_t kTagRhdRs = 0x2001U;
constexpr uint32_t kTagRhdAg = 0x2002U;
constexpr uint32_t kTagRhdFold = 0x2003U;
constexpr uint32_t kTagRhdSmall = 0x2004U;
constexpr uint32_t kTagTreeRed = 0x3001U;
constexpr uint32_t kTagTreeBcast = 0x3002U;
constexpr uint32_t kTagAllToAll = 0x4001U;
constexpr uint32_t kTagAllToAllV = 0x4002U;

template <typename T>
inline void apply_reduce(T* dst, const T* src, size_t n, ReduceOp op) noexcept {
  switch (op) {
    case ReduceOp::Sum:
    case ReduceOp::Avg:
      for (size_t i = 0; i < n; ++i) dst[i] += src[i];
      break;
    case ReduceOp::Max:
      for (size_t i = 0; i < n; ++i) dst[i] = std::max(dst[i], src[i]);
      break;
    case ReduceOp::Min:
      for (size_t i = 0; i < n; ++i) dst[i] = std::min(dst[i], src[i]);
      break;
  }
}

template <typename T>
inline void finalize_avg(T* buf, size_t n, int world_size, ReduceOp op) noexcept {
  if (op == ReduceOp::Avg && world_size > 1) {
    const T inv = static_cast<T>(1.0 / static_cast<double>(world_size));
    for (size_t i = 0; i < n; ++i) buf[i] *= inv;
  }
}

inline bool is_power_of_two(int n) noexcept {
  return n > 0 && (n & (n - 1)) == 0;
}

inline int highest_pow2_leq(int n) noexcept {
  int p = 1;
  while ((p << 1) <= n) p <<= 1;
  return p;
}

inline int ilog2_exact(int pow2) noexcept {
  int bits = 0;
  while ((1 << bits) < pow2) ++bits;
  return bits;
}

inline int ilog2_ceil(int n) noexcept {
  int bits = 0;
  while ((1 << bits) < n) ++bits;
  return bits;
}

struct ChunkPartition {
  std::vector<size_t> offsets;
  std::vector<size_t> counts;
  size_t max_count = 0;
};

ChunkPartition partition_chunks(size_t total_count, int num_chunks) {
  ChunkPartition part;
  part.offsets.resize(static_cast<size_t>(num_chunks));
  part.counts.resize(static_cast<size_t>(num_chunks));
  const size_t n = static_cast<size_t>(num_chunks);
  const size_t base = total_count / n;
  const size_t rem = total_count % n;
  size_t off = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t c = base + (i < rem ? 1 : 0);
    part.offsets[i] = off;
    part.counts[i] = c;
    if (c > part.max_count) part.max_count = c;
    off += c;
  }
  return part;
}

} // namespace

// ---------------------------------------------------------------------------
// Lifecycle & Factories
// ---------------------------------------------------------------------------
Communicator::Communicator(
    int rank,
    int world_size,
    TransportKind kind,
    std::string rendezvous_id,
    size_t slot_bytes,
    size_t auto_crossover_bytes,
    std::shared_ptr<Transport> transport)
    : rank_(rank),
      world_size_(world_size),
      transport_kind_(kind),
      rendezvous_id_(std::move(rendezvous_id)),
      slot_bytes_(slot_bytes),
      auto_crossover_bytes_(auto_crossover_bytes),
      transport_(std::move(transport)) {}

Communicator::~Communicator() = default;
Communicator::Communicator(Communicator&&) noexcept = default;
Communicator& Communicator::operator=(Communicator&&) noexcept = default;

std::vector<std::unique_ptr<Communicator>> Communicator::create_in_process_mesh(
    int world_size, size_t slot_bytes) {
  auto transports = make_in_process_transports(world_size, slot_bytes);
  std::vector<std::unique_ptr<Communicator>> comms;
  comms.reserve(static_cast<size_t>(world_size));
  for (int r = 0; r < world_size; ++r) {
    comms.push_back(std::unique_ptr<Communicator>(new Communicator(
        r,
        world_size,
        TransportKind::InProcess,
        "inproc",
        slot_bytes,
        256 * 1024,
        std::move(transports[static_cast<size_t>(r)]))));
  }
  return comms;
}

std::unique_ptr<Communicator> Communicator::create_posix_shm(
    int rank, int world_size, const std::string& rendezvous_id, size_t slot_bytes) {
  auto transport = make_posix_shm_transport(rank, world_size, rendezvous_id, slot_bytes);
  return std::unique_ptr<Communicator>(new Communicator(
      rank,
      world_size,
      TransportKind::PosixShm,
      rendezvous_id,
      slot_bytes,
      256 * 1024,
      std::move(transport)));
}

std::unique_ptr<Communicator> Communicator::create_tcp(
    int rank, int world_size, const std::string& host, uint16_t base_port) {
  auto transport = make_tcp_transport(rank, world_size, host, base_port);
  return std::unique_ptr<Communicator>(new Communicator(
      rank,
      world_size,
      TransportKind::Tcp,
      host + ":" + std::to_string(base_port),
      512 * 1024,
      256 * 1024,
      std::move(transport)));
}

std::unique_ptr<Communicator> Communicator::create(const CommConfig& config) {
  switch (config.transport) {
    case TransportKind::PosixShm: {
      auto c = create_posix_shm(
          config.rank, config.world_size, config.rendezvous_id, config.slot_bytes);
      c->set_auto_crossover_bytes(config.auto_crossover_bytes);
      return c;
    }
    case TransportKind::Tcp: {
      auto c = create_tcp(
          config.rank, config.world_size, config.tcp_host, config.tcp_base_port);
      c->set_auto_crossover_bytes(config.auto_crossover_bytes);
      return c;
    }
    case TransportKind::InProcess:
      if (config.world_size == 1) {
        return std::move(create_in_process_mesh(1, config.slot_bytes)[0]);
      }
      throw std::invalid_argument(
          "miniccl: use Communicator::create_in_process_mesh() for multi-rank InProcess meshes");
  }
  throw std::invalid_argument("miniccl: unknown TransportKind");
}

std::unique_ptr<Communicator> Communicator::split(int color, int key) {
  struct SplitTuple {
    int32_t color;
    int32_t key;
    int32_t rank;
  };
  SplitTuple mine{color, key, rank_};
  std::vector<SplitTuple> all(static_cast<size_t>(world_size_));
  all_gather(&mine, all.data(), sizeof(SplitTuple), AllReduceAlgo::Ring);

  std::vector<SplitTuple> members;
  for (const auto& t : all) {
    if (t.color == color) members.push_back(t);
  }
  std::sort(members.begin(), members.end(), [](const SplitTuple& a, const SplitTuple& b) {
    if (a.key != b.key) return a.key < b.key;
    return a.rank < b.rank;
  });

  int new_rank = 0;
  const int new_world = static_cast<int>(members.size());
  for (int i = 0; i < new_world; ++i) {
    if (members[static_cast<size_t>(i)].rank == rank_) {
      new_rank = i;
      break;
    }
  }

  // Dedicated monotonic split counter ensures reset_stats() cannot cause sub-comm ID collisions.
  const uint64_t split_seq = ++split_seq_;

  const std::string sub_id =
      rendezvous_id_ + "_s" + std::to_string(split_seq) + "_c" + std::to_string(color);

  if (new_world == 1) {
    auto single = make_in_process_transports(1, slot_bytes_)[0];
    return std::unique_ptr<Communicator>(new Communicator(
        0, 1, TransportKind::InProcess, sub_id, slot_bytes_, auto_crossover_bytes_, std::move(single)));
  }

  auto sub_transport = transport_->create_sub_transport(
      new_rank, new_world, sub_id, color, split_seq, slot_bytes_);
  return std::unique_ptr<Communicator>(new Communicator(
      new_rank,
      new_world,
      transport_kind_,
      sub_id,
      slot_bytes_,
      auto_crossover_bytes_,
      std::move(sub_transport)));
}

std::string Communicator::make_shm_name(const std::string& rendezvous_id) {
  return derive_shm_name(rendezvous_id);
}

void Communicator::unlink_posix_shm(const std::string& rendezvous_id) {
  unlink_posix_shm_by_id(rendezvous_id);
}

// ---------------------------------------------------------------------------
// Point-to-Point & Barrier
// ---------------------------------------------------------------------------
void Communicator::barrier() {
  transport_->barrier();
  ++stats_.collective_calls;
}

void Communicator::send(const void* buf, size_t bytes, int dst, uint32_t tag) {
  transport_->send(buf, bytes, dst, tag);
  stats_.bytes_sent += bytes;
}

void Communicator::recv(void* buf, size_t bytes, int src, uint32_t tag) {
  transport_->recv(buf, bytes, src, tag);
  stats_.bytes_received += bytes;
}

void Communicator::sendrecv(
    const void* send_buf,
    size_t send_bytes,
    int dst,
    void* recv_buf,
    size_t recv_bytes,
    int src,
    uint32_t tag) {
  transport_->sendrecv(send_buf, send_bytes, dst, recv_buf, recv_bytes, src, tag);
  stats_.bytes_sent += send_bytes;
  stats_.bytes_received += recv_bytes;
  ++stats_.sendrecv_calls;
}

// ---------------------------------------------------------------------------
// Binomial Tree Broadcast: ceil(log2(N)) steps
// ---------------------------------------------------------------------------
void Communicator::broadcast(void* buf, size_t bytes, int root) {
  ++stats_.collective_calls;
  if (world_size_ <= 1 || bytes == 0) return;
  if (root < 0 || root >= world_size_) {
    throw std::out_of_range("miniccl broadcast: root out of bounds");
  }

  const int rel = (rank_ - root + world_size_) % world_size_;
  const int steps = ilog2_ceil(world_size_);

  // Top-down binomial tree: root (rel==0) sends at stride 2^(steps-1) down to 1.
  for (int s = steps - 1; s >= 0; --s) {
    const int stride = 1 << s;
    const int mask = (stride << 1) - 1;
    if ((rel & mask) == 0) {
      if (rel + stride < world_size_) {
        const int dst = (root + rel + stride) % world_size_;
        send(buf, bytes, dst, kTagTreeBcast);
      }
    } else if ((rel & (stride - 1)) == 0) {
      const int src = (root + rel - stride) % world_size_;
      recv(buf, bytes, src, kTagTreeBcast);
    }
  }
}

// ---------------------------------------------------------------------------
// Ring-AllReduce: 2(N-1) steps, bandwidth-optimal 2*(N-1)/N * M bytes
// ---------------------------------------------------------------------------
template <typename T>
void Communicator::all_reduce_ring(T* buf, size_t count, ReduceOp op) {
  if (world_size_ <= 1 || count == 0) return;

  const ChunkPartition part = partition_chunks(count, world_size_);
  const size_t scratch_bytes = part.max_count * sizeof(T);
  if (scratch_.size() < scratch_bytes) {
    scratch_.resize(scratch_bytes);
  }
  auto* recv_tmp = reinterpret_cast<T*>(scratch_.data());

  const int next = (rank_ + 1) % world_size_;
  const int prev = (rank_ - 1 + world_size_) % world_size_;

  // Phase 1: Scatter-Reduce (N - 1 steps)
  for (int step = 0; step < world_size_ - 1; ++step) {
    const int send_chunk = (rank_ - step + world_size_) % world_size_;
    const int recv_chunk = (rank_ - step - 1 + world_size_) % world_size_;
    const size_t send_cnt = part.counts[static_cast<size_t>(send_chunk)];
    const size_t recv_cnt = part.counts[static_cast<size_t>(recv_chunk)];

    sendrecv(
        buf + part.offsets[static_cast<size_t>(send_chunk)],
        send_cnt * sizeof(T),
        next,
        recv_tmp,
        recv_cnt * sizeof(T),
        prev,
        kTagRingRs);

    if (recv_cnt > 0) {
      apply_reduce(buf + part.offsets[static_cast<size_t>(recv_chunk)], recv_tmp, recv_cnt, op);
    }
  }

  // Phase 2: AllGather (N - 1 steps)
  for (int step = 0; step < world_size_ - 1; ++step) {
    const int send_chunk = (rank_ - step + 1 + world_size_) % world_size_;
    const int recv_chunk = (rank_ - step + world_size_) % world_size_;
    const size_t send_cnt = part.counts[static_cast<size_t>(send_chunk)];
    const size_t recv_cnt = part.counts[static_cast<size_t>(recv_chunk)];

    sendrecv(
        buf + part.offsets[static_cast<size_t>(send_chunk)],
        send_cnt * sizeof(T),
        next,
        buf + part.offsets[static_cast<size_t>(recv_chunk)],
        recv_cnt * sizeof(T),
        prev,
        kTagRingAg);
  }

  finalize_avg(buf, count, world_size_, op);
}

// ---------------------------------------------------------------------------
// Rabenseifner Recursive Halving-Doubling AllReduce:
//   2*log2(N) steps, latency-optimal AND bandwidth-optimal 2*(N-1)/N * M bytes
// ---------------------------------------------------------------------------
template <typename T>
void Communicator::all_reduce_rabenseifner(T* buf, size_t count, ReduceOp op) {
  if (world_size_ <= 1 || count == 0) return;

  // Handle non-power-of-two world_size via standard Rabenseifner power-of-2 folding:
  // fold extra ranks r >= p2 into r - p2, run RHD on [0, p2), then scatter result back.
  const int p2 = highest_pow2_leq(world_size_);
  const int rem = world_size_ - p2;

  if (rem > 0) {
    const size_t total_bytes = count * sizeof(T);
    if (scratch_.size() < total_bytes) scratch_.resize(total_bytes);
    auto* tmp = reinterpret_cast<T*>(scratch_.data());

    if (rank_ >= p2) {
      const int partner = rank_ - p2;
      send(buf, total_bytes, partner, kTagRhdFold);
      recv(buf, total_bytes, partner, kTagRhdFold);
      return;
    }
    if (rank_ < rem) {
      const int partner = rank_ + p2;
      recv(tmp, total_bytes, partner, kTagRhdFold);
      apply_reduce(buf, tmp, count, op);
    }
  }

  const int n = p2;
  const int steps = ilog2_exact(n);

  // Small payload case (count < n): Recursive Doubling exchanges full buffer in log2(N) steps.
  if (count < static_cast<size_t>(n)) {
    const size_t total_bytes = count * sizeof(T);
    if (scratch_.size() < total_bytes) scratch_.resize(total_bytes);
    auto* tmp = reinterpret_cast<T*>(scratch_.data());

    for (int bit = 0; bit < steps; ++bit) {
      const int peer = rank_ ^ (1 << bit);
      sendrecv(buf, total_bytes, peer, tmp, total_bytes, peer, kTagRhdSmall);
      apply_reduce(buf, tmp, count, op);
    }
  } else {
    // Standard Rabenseifner:
    //   Phase 1: Recursive Halving (Reduce-Scatter) over n logical blocks
    //   Phase 2: Recursive Doubling (AllGather) over n logical blocks
    const ChunkPartition part = partition_chunks(count, n);

    auto range_offset = [&](int blk_lo) -> size_t {
      return part.offsets[static_cast<size_t>(blk_lo)];
    };
    auto range_count = [&](int blk_lo, int blk_hi) -> size_t {
      const size_t end_off = (blk_hi == n)
                                 ? count
                                 : part.offsets[static_cast<size_t>(blk_hi)];
      return end_off - part.offsets[static_cast<size_t>(blk_lo)];
    };

    const size_t max_half_bytes = range_count(0, n / 2 + 1) * sizeof(T);
    if (scratch_.size() < max_half_bytes) scratch_.resize(max_half_bytes);
    auto* recv_tmp = reinterpret_cast<T*>(scratch_.data());

    int blk_lo = 0;
    int blk_hi = n;

    // Phase 1: Recursive Halving (MSB down to LSB)
    for (int bit = steps - 1; bit >= 0; --bit) {
      const int mask = 1 << bit;
      const int peer = rank_ ^ mask;
      const int mid = blk_lo + (blk_hi - blk_lo) / 2;

      int send_lo, send_hi, keep_lo, keep_hi;
      if ((rank_ & mask) == 0) {
        keep_lo = blk_lo;
        keep_hi = mid;
        send_lo = mid;
        send_hi = blk_hi;
      } else {
        send_lo = blk_lo;
        send_hi = mid;
        keep_lo = mid;
        keep_hi = blk_hi;
      }

      const size_t send_off = range_offset(send_lo);
      const size_t send_cnt = range_count(send_lo, send_hi);
      const size_t keep_off = range_offset(keep_lo);
      const size_t keep_cnt = range_count(keep_lo, keep_hi);

      sendrecv(
          buf + send_off,
          send_cnt * sizeof(T),
          peer,
          recv_tmp,
          keep_cnt * sizeof(T),
          peer,
          kTagRhdRs);

      apply_reduce(buf + keep_off, recv_tmp, keep_cnt, op);
      blk_lo = keep_lo;
      blk_hi = keep_hi;
    }

    // Now rank_ holds fully reduced block [rank_, rank_ + 1).
    // Phase 2: Recursive Doubling (LSB up to MSB)
    for (int bit = 0; bit < steps; ++bit) {
      const int mask = 1 << bit;
      const int peer = rank_ ^ mask;
      const int span = blk_hi - blk_lo;

      int peer_lo, peer_hi;
      if ((rank_ & mask) == 0) {
        peer_lo = blk_hi;
        peer_hi = blk_hi + span;
      } else {
        peer_lo = blk_lo - span;
        peer_hi = blk_lo;
      }

      const size_t my_off = range_offset(blk_lo);
      const size_t my_cnt = range_count(blk_lo, blk_hi);
      const size_t peer_off = range_offset(peer_lo);
      const size_t peer_cnt = range_count(peer_lo, peer_hi);

      sendrecv(
          buf + my_off,
          my_cnt * sizeof(T),
          peer,
          buf + peer_off,
          peer_cnt * sizeof(T),
          peer,
          kTagRhdAg);

      blk_lo = std::min(blk_lo, peer_lo);
      blk_hi = std::max(blk_hi, peer_hi);
    }
  }

  finalize_avg(buf, count, world_size_, op);

  // Unfold result back to extra ranks [p2, world_size_)
  if (rem > 0 && rank_ < rem) {
    send(buf, count * sizeof(T), rank_ + p2, kTagRhdFold);
  }
}

// ---------------------------------------------------------------------------
// Binomial Tree AllReduce: Reduce to root 0 + Binomial Broadcast from root 0
// ---------------------------------------------------------------------------
template <typename T>
void Communicator::all_reduce_tree(T* buf, size_t count, ReduceOp op) {
  if (world_size_ <= 1 || count == 0) return;

  const size_t total_bytes = count * sizeof(T);
  if (scratch_.size() < total_bytes) scratch_.resize(total_bytes);
  auto* recv_tmp = reinterpret_cast<T*>(scratch_.data());

  const int steps = ilog2_ceil(world_size_);

  // Phase 1: Bottom-up Binomial Tree Reduce to rank 0
  for (int s = 0; s < steps; ++s) {
    const int stride = 1 << s;
    const int mask = (stride << 1) - 1;
    if ((rank_ & mask) == 0) {
      if (rank_ + stride < world_size_) {
        recv(recv_tmp, total_bytes, rank_ + stride, kTagTreeRed);
        apply_reduce(buf, recv_tmp, count, op);
      }
    } else if ((rank_ & (stride - 1)) == 0) {
      send(buf, total_bytes, rank_ - stride, kTagTreeRed);
      break;
    }
  }

  if (rank_ == 0) {
    finalize_avg(buf, count, world_size_, op);
  }

  // Phase 2: Top-down Binomial Tree Broadcast from rank 0
  for (int s = steps - 1; s >= 0; --s) {
    const int stride = 1 << s;
    const int mask = (stride << 1) - 1;
    if ((rank_ & mask) == 0) {
      if (rank_ + stride < world_size_) {
        send(buf, total_bytes, rank_ + stride, kTagTreeBcast);
      }
    } else if ((rank_ & (stride - 1)) == 0) {
      recv(buf, total_bytes, rank_ - stride, kTagTreeBcast);
    }
  }
}

template <typename T>
void Communicator::all_reduce_impl(T* buf, size_t count, ReduceOp op, AllReduceAlgo algo) {
  ++stats_.collective_calls;
  if (world_size_ <= 1 || count == 0) return;

  AllReduceAlgo chosen = algo;
  if (chosen == AllReduceAlgo::Auto) {
    const size_t payload_bytes = count * sizeof(T);
    chosen = (payload_bytes <= auto_crossover_bytes_) ? AllReduceAlgo::Rabenseifner
                                                      : AllReduceAlgo::Ring;
  }

  switch (chosen) {
    case AllReduceAlgo::Ring:
      all_reduce_ring(buf, count, op);
      break;
    case AllReduceAlgo::Rabenseifner:
      all_reduce_rabenseifner(buf, count, op);
      break;
    case AllReduceAlgo::Tree:
      all_reduce_tree(buf, count, op);
      break;
    case AllReduceAlgo::Auto:
      all_reduce_ring(buf, count, op);
      break;
  }
}

void Communicator::all_reduce(float* buf, size_t count, ReduceOp op, AllReduceAlgo algo) {
  all_reduce_impl(buf, count, op, algo);
}

void Communicator::all_reduce_f64(double* buf, size_t count, ReduceOp op, AllReduceAlgo algo) {
  all_reduce_impl(buf, count, op, algo);
}

// ---------------------------------------------------------------------------
// ReduceScatter: rank r receives reduced shard [r * recv_count, (r+1) * recv_count)
// ---------------------------------------------------------------------------
void Communicator::reduce_scatter(
    const float* send_buf,
    float* recv_buf,
    size_t recv_count,
    ReduceOp op,
    AllReduceAlgo algo) {
  ++stats_.collective_calls;
  if (recv_count == 0) return;
  if (send_buf == nullptr || recv_buf == nullptr) {
    throw std::invalid_argument("miniccl reduce_scatter: null buffer for non-zero recv_count");
  }
  if (world_size_ <= 1) {
    std::memmove(recv_buf, send_buf, recv_count * sizeof(float));
    return;
  }

  const size_t total_count = static_cast<size_t>(world_size_) * recv_count;
  const size_t total_bytes = total_count * sizeof(float);
  const size_t chunk_bytes = recv_count * sizeof(float);

  // Use Recursive Halving if requested and power-of-two world_size
  if ((algo == AllReduceAlgo::Rabenseifner ||
       (algo == AllReduceAlgo::Auto && total_bytes <= auto_crossover_bytes_)) &&
      is_power_of_two(world_size_)) {
    std::vector<float> work(send_buf, send_buf + total_count);
    const size_t half_bytes = (total_count / 2) * sizeof(float);
    if (scratch_.size() < half_bytes) scratch_.resize(half_bytes);
    auto* recv_tmp = reinterpret_cast<float*>(scratch_.data());

    const int steps = ilog2_exact(world_size_);
    int blk_lo = 0;
    int blk_hi = world_size_;
    for (int bit = steps - 1; bit >= 0; --bit) {
      const int mask = 1 << bit;
      const int peer = rank_ ^ mask;
      const int half_blocks = (blk_hi - blk_lo) / 2;
      const int mid = blk_lo + half_blocks;
      int send_lo, keep_lo;
      if ((rank_ & mask) == 0) {
        keep_lo = blk_lo;
        send_lo = mid;
        blk_hi = mid;
      } else {
        send_lo = blk_lo;
        keep_lo = mid;
        blk_lo = mid;
      }
      const size_t span_cnt = static_cast<size_t>(half_blocks) * recv_count;
      sendrecv(
          work.data() + static_cast<size_t>(send_lo) * recv_count,
          span_cnt * sizeof(float),
          peer,
          recv_tmp,
          span_cnt * sizeof(float),
          peer,
          kTagRhdRs);
      apply_reduce(work.data() + static_cast<size_t>(keep_lo) * recv_count, recv_tmp, span_cnt, op);
    }
    std::memcpy(recv_buf, work.data() + static_cast<size_t>(rank_) * recv_count, chunk_bytes);
    finalize_avg(recv_buf, recv_count, world_size_, op);
    return;
  }

  // Ring Reduce-Scatter: N-1 steps so rank r finishes holding reduced shard r.
  const int next = (rank_ + 1) % world_size_;
  const int prev = (rank_ - 1 + world_size_) % world_size_;

  std::vector<float> work(recv_count);
  std::vector<float> recv_tmp(recv_count);

  // Initialize first outgoing chunk: (rank_ - 1 + N) % N
  int send_idx = (rank_ - 1 + world_size_) % world_size_;
  std::memcpy(work.data(), send_buf + static_cast<size_t>(send_idx) * recv_count, chunk_bytes);

  for (int step = 0; step < world_size_ - 1; ++step) {
    const int recv_idx = (rank_ - step - 2 + 2 * world_size_) % world_size_;
    sendrecv(work.data(), chunk_bytes, next, recv_tmp.data(), chunk_bytes, prev, kTagRingRs);
    // Reduce received partial chunk with our local contribution for recv_idx
    const float* local_slice = send_buf + static_cast<size_t>(recv_idx) * recv_count;
    std::memcpy(work.data(), local_slice, chunk_bytes);
    apply_reduce(work.data(), recv_tmp.data(), recv_count, op);
  }

  std::memcpy(recv_buf, work.data(), chunk_bytes);
  finalize_avg(recv_buf, recv_count, world_size_, op);
}

// ---------------------------------------------------------------------------
// AllGather: Ring or Recursive Doubling
// ---------------------------------------------------------------------------
void Communicator::all_gather(
    const void* send_buf, void* recv_buf, size_t send_bytes, AllReduceAlgo algo) {
  ++stats_.collective_calls;
  if (send_bytes == 0) return;
  if (send_buf == nullptr || recv_buf == nullptr) {
    throw std::invalid_argument("miniccl all_gather: null buffer for non-zero send_bytes");
  }

  auto* dst = static_cast<uint8_t*>(recv_buf);
  std::memmove(dst + static_cast<size_t>(rank_) * send_bytes, send_buf, send_bytes);
  if (world_size_ <= 1) return;

  if ((algo == AllReduceAlgo::Rabenseifner ||
       (algo == AllReduceAlgo::Auto &&
        send_bytes * static_cast<size_t>(world_size_) <= auto_crossover_bytes_)) &&
      is_power_of_two(world_size_)) {
    const int steps = ilog2_exact(world_size_);
    int blk_lo = rank_;
    int blk_hi = rank_ + 1;
    for (int bit = 0; bit < steps; ++bit) {
      const int mask = 1 << bit;
      const int peer = rank_ ^ mask;
      const int span = blk_hi - blk_lo;
      const int peer_lo = ((rank_ & mask) == 0) ? blk_hi : (blk_lo - span);
      const size_t xfer_bytes = static_cast<size_t>(span) * send_bytes;
      sendrecv(
          dst + static_cast<size_t>(blk_lo) * send_bytes,
          xfer_bytes,
          peer,
          dst + static_cast<size_t>(peer_lo) * send_bytes,
          xfer_bytes,
          peer,
          kTagRhdAg);
      blk_lo = std::min(blk_lo, peer_lo);
      blk_hi = std::max(blk_hi, peer_lo + span);
    }
    return;
  }

  // Ring AllGather (N - 1 steps)
  const int next = (rank_ + 1) % world_size_;
  const int prev = (rank_ - 1 + world_size_) % world_size_;
  for (int step = 0; step < world_size_ - 1; ++step) {
    const int send_idx = (rank_ - step + world_size_) % world_size_;
    const int recv_idx = (rank_ - step - 1 + world_size_) % world_size_;
    sendrecv(
        dst + static_cast<size_t>(send_idx) * send_bytes,
        send_bytes,
        next,
        dst + static_cast<size_t>(recv_idx) * send_bytes,
        send_bytes,
        prev,
        kTagRingAg);
  }
}

// ---------------------------------------------------------------------------
// MoE All-to-All (uniform and variable-length imbalanced expert routing)
// ---------------------------------------------------------------------------
void Communicator::all_to_all(const void* send_buf, void* recv_buf, size_t bytes_per_peer) {
  ++stats_.collective_calls;
  if (bytes_per_peer == 0) return;
  if (send_buf == nullptr || recv_buf == nullptr) {
    throw std::invalid_argument("miniccl all_to_all: null buffer for non-zero bytes_per_peer");
  }

  const size_t total_bytes = static_cast<size_t>(world_size_) * bytes_per_peer;
  const auto* src_raw = static_cast<const uint8_t*>(send_buf);
  auto* dst = static_cast<uint8_t*>(recv_buf);

  // Guard in-place / overlapping send_buf and recv_buf against overwriting unread peer slices.
  const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src_raw);
  const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst);
  const bool overlaps = (s_lo < d_lo + total_bytes) && (d_lo < s_lo + total_bytes);
  std::vector<uint8_t> staged;
  const uint8_t* src = src_raw;
  if (overlaps && world_size_ > 1) {
    staged.assign(src_raw, src_raw + total_bytes);
    src = staged.data();
  }

  // Self slice copy
  std::memmove(
      dst + static_cast<size_t>(rank_) * bytes_per_peer,
      src + static_cast<size_t>(rank_) * bytes_per_peer,
      bytes_per_peer);

  // N - 1 contention-free permutation rounds
  for (int step = 1; step < world_size_; ++step) {
    const int peer_dst = (rank_ + step) % world_size_;
    const int peer_src = (rank_ - step + world_size_) % world_size_;
    sendrecv(
        src + static_cast<size_t>(peer_dst) * bytes_per_peer,
        bytes_per_peer,
        peer_dst,
        dst + static_cast<size_t>(peer_src) * bytes_per_peer,
        bytes_per_peer,
        peer_src,
        kTagAllToAll);
  }
}

void Communicator::all_to_all_v(
    const void* send_buf,
    const size_t* send_counts,
    const size_t* send_displs,
    void* recv_buf,
    const size_t* recv_counts,
    const size_t* recv_displs) {
  ++stats_.collective_calls;
  if (world_size_ <= 0) return;
  if (!send_counts || !send_displs || !recv_counts || !recv_displs) {
    throw std::invalid_argument("miniccl all_to_all_v: counts/displs arrays must be non-null");
  }

  const auto* src_raw = static_cast<const uint8_t*>(send_buf);
  auto* dst = static_cast<uint8_t*>(recv_buf);

  size_t max_send_end = 0;
  size_t max_recv_end = 0;
  for (int p = 0; p < world_size_; ++p) {
    const size_t sc = send_counts[static_cast<size_t>(p)];
    const size_t rc = recv_counts[static_cast<size_t>(p)];
    if (sc > 0) {
      if (src_raw == nullptr) {
        throw std::invalid_argument("miniccl all_to_all_v: send_buf is null with non-zero count");
      }
      max_send_end = std::max(max_send_end, send_displs[static_cast<size_t>(p)] + sc);
    }
    if (rc > 0) {
      if (dst == nullptr) {
        throw std::invalid_argument("miniccl all_to_all_v: recv_buf is null with non-zero count");
      }
      max_recv_end = std::max(max_recv_end, recv_displs[static_cast<size_t>(p)] + rc);
    }
  }

  std::vector<uint8_t> staged;
  const uint8_t* src = src_raw;
  if (world_size_ > 1 && max_send_end > 0 && max_recv_end > 0) {
    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src_raw);
    const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst);
    if ((s_lo < d_lo + max_recv_end) && (d_lo < s_lo + max_send_end)) {
      staged.assign(src_raw, src_raw + max_send_end);
      src = staged.data();
    }
  }

  const size_t self_r = static_cast<size_t>(rank_);
  if (send_counts[self_r] != recv_counts[self_r]) {
    throw std::invalid_argument("miniccl all_to_all_v: self send/recv count mismatch");
  }
  if (send_counts[self_r] > 0) {
    std::memmove(dst + recv_displs[self_r], src + send_displs[self_r], send_counts[self_r]);
  }

  for (int step = 1; step < world_size_; ++step) {
    const int peer_dst = (rank_ + step) % world_size_;
    const int peer_src = (rank_ - step + world_size_) % world_size_;
    const size_t sc = send_counts[static_cast<size_t>(peer_dst)];
    const size_t rc = recv_counts[static_cast<size_t>(peer_src)];
    if (sc == 0 && rc == 0) continue;
    // Guard pointer arithmetic when sc == 0 or rc == 0 (avoid nullptr + offset UB).
    const uint8_t* s_ptr = (sc > 0) ? (src + send_displs[static_cast<size_t>(peer_dst)]) : nullptr;
    uint8_t* r_ptr = (rc > 0) ? (dst + recv_displs[static_cast<size_t>(peer_src)]) : nullptr;
    sendrecv(s_ptr, sc, peer_dst, r_ptr, rc, peer_src, kTagAllToAllV);
  }
}

} // namespace meshgrad

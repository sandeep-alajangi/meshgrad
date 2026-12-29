#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace meshgrad {

/// Reduction operator supported by collective reduction primitives.
enum class ReduceOp : int {
  Sum = 0,
  Avg = 1,
  Max = 2,
  Min = 3,
};

/// Algorithm selector for AllReduce (and ReduceScatter/AllGather where applicable).
enum class AllReduceAlgo : int {
  Auto = 0,         ///< Selects Rabenseifner for small/medium payloads, Ring above crossover
  Ring = 1,         ///< Bandwidth-optimal 2(N-1) step Ring Scatter-Reduce + AllGather
  Rabenseifner = 2, ///< Latency+BW-optimal 2*log2(N) step Recursive Halving-Doubling
  Tree = 3,         ///< 2*ceil(log2(N)) step Binomial Tree Reduce + Broadcast
};

/// Underlying inter-rank transport mechanism.
enum class TransportKind : int {
  InProcess = 0, ///< Shared heap lock-free ring buffers (multi-threaded single process)
  PosixShm = 1,  ///< POSIX shm_open + mmap lock-free ring buffers (multi-process intra-node)
  Tcp = 2,       ///< Full-duplex non-blocking POSIX TCP sockets with poll()
};

/// Configuration for creating a rank communicator.
struct CommConfig {
  int rank = 0;
  int world_size = 1;
  TransportKind transport = TransportKind::PosixShm;
  std::string rendezvous_id = "meshgrad_default";
  std::string tcp_host = "127.0.0.1";
  uint16_t tcp_base_port = 29500;
  size_t slot_bytes = 512 * 1024;           ///< 512 KiB per SPSC slot (2 slots = 1 MiB/channel)
  size_t auto_crossover_bytes = 256 * 1024; ///< Heuristic crossover between Rabenseifner and Ring
};

/// Cumulative traffic and invocation counters per rank.
struct CommStats {
  uint64_t bytes_sent = 0;
  uint64_t bytes_received = 0;
  uint64_t sendrecv_calls = 0;
  uint64_t collective_calls = 0;
};

/**
 * Analytical Hockney (alpha-beta-gamma) performance model for collectives.
 *
 * Given per-step startup latency alpha (us), per-link unidirectional bandwidth
 * B (bytes/us == MB/s), and per-byte reduction cost gamma (us/byte):
 *
 *   Ring-AllReduce:
 *     T_ring(N, M) = 2(N - 1) * alpha + 2 * ((N - 1) / N) * (M / B) + ((N - 1) / N) * M * gamma
 *
 *   Rabenseifner Recursive Halving-Doubling (N = 2^p, M >= N floats):
 *     T_rhd(N, M)  = 2 * log2(N) * alpha + 2 * ((N - 1) / N) * (M / B) + ((N - 1) / N) * M * gamma
 *
 *   Binomial Tree AllReduce (Reduce to root + Broadcast):
 *     T_tree(N, M) = 2 * ceil(log2(N)) * (alpha + M / B) + ceil(log2(N)) * M * gamma
 *
 *   MoE All-to-All (uniform M bytes total per rank, M/N per peer):
 *     T_a2a(N, M)  = (N - 1) * alpha + ((N - 1) / N) * (M / B)
 */
struct AlphaBetaModel {
  double alpha_us = 1.5;        ///< Per-message startup/synchronization latency (microseconds)
  double bw_gbps = 20.0;        ///< Effective unidirectional per-rank link bandwidth (GB/s = bytes/ns)
  double gamma_ns_per_byte = 0; ///< Optional compute cost per reduced byte (ns/byte)

  [[nodiscard]] double bytes_per_us() const noexcept {
    // 1 GB/s = 1e9 bytes/s = 1000 bytes/us
    return bw_gbps * 1000.0;
  }

  [[nodiscard]] double predict_ring_allreduce_us(int N, size_t bytes) const noexcept {
    if (N <= 1) return 0.0;
    const double n = static_cast<double>(N);
    const double m = static_cast<double>(bytes);
    const double frac = (n - 1.0) / n;
    return 2.0 * (n - 1.0) * alpha_us + 2.0 * frac * (m / bytes_per_us()) +
           frac * m * (gamma_ns_per_byte * 1e-3);
  }

  [[nodiscard]] double predict_rabenseifner_allreduce_us(int N, size_t bytes) const noexcept {
    if (N <= 1) return 0.0;
    const double n = static_cast<double>(N);
    const double m = static_cast<double>(bytes);
    const double steps = std::ceil(std::log2(n));
    const double frac = (n - 1.0) / n;
    return 2.0 * steps * alpha_us + 2.0 * frac * (m / bytes_per_us()) +
           frac * m * (gamma_ns_per_byte * 1e-3);
  }

  [[nodiscard]] double predict_tree_allreduce_us(int N, size_t bytes) const noexcept {
    if (N <= 1) return 0.0;
    const double n = static_cast<double>(N);
    const double m = static_cast<double>(bytes);
    const double steps = std::ceil(std::log2(n));
    return 2.0 * steps * (alpha_us + m / bytes_per_us()) +
           steps * m * (gamma_ns_per_byte * 1e-3);
  }

  [[nodiscard]] double predict_all_to_all_us(int N, size_t total_bytes_per_rank) const noexcept {
    if (N <= 1) return 0.0;
    const double n = static_cast<double>(N);
    const double m = static_cast<double>(total_bytes_per_rank);
    const double frac = (n - 1.0) / n;
    return (n - 1.0) * alpha_us + frac * (m / bytes_per_us());
  }

  /// Algorithm bandwidth: payload_bytes / elapsed_time (GB/s).
  [[nodiscard]] static double alg_bandwidth_gbps(size_t bytes, double elapsed_us) noexcept {
    if (elapsed_us <= 0.0) return 0.0;
    return (static_cast<double>(bytes) / elapsed_us) / 1000.0;
  }

  /// Standard NCCL Bus Bandwidth for AllReduce: 2 * (N-1)/N * algbw (GB/s).
  [[nodiscard]] static double allreduce_bus_bandwidth_gbps(
      int N, size_t bytes, double elapsed_us) noexcept {
    if (N <= 1 || elapsed_us <= 0.0) return 0.0;
    const double factor = 2.0 * static_cast<double>(N - 1) / static_cast<double>(N);
    return factor * alg_bandwidth_gbps(bytes, elapsed_us);
  }

  /// Standard Bus Bandwidth for ReduceScatter / AllGather / All-to-All: (N-1)/N * algbw (GB/s).
  [[nodiscard]] static double single_phase_bus_bandwidth_gbps(
      int N, size_t bytes, double elapsed_us) noexcept {
    if (N <= 1 || elapsed_us <= 0.0) return 0.0;
    const double factor = static_cast<double>(N - 1) / static_cast<double>(N);
    return factor * alg_bandwidth_gbps(bytes, elapsed_us);
  }

  /// Fit alpha (us) and B (GB/s) from a small-payload and large-payload Ring measurement.
  [[nodiscard]] static AlphaBetaModel fit_from_ring(
      int N, size_t small_bytes, double small_us, size_t large_bytes, double large_us) noexcept {
    AlphaBetaModel m;
    if (N <= 1 || large_bytes <= small_bytes) return m;
    const double n = static_cast<double>(N);
    const double frac = 2.0 * (n - 1.0) / n;
    const double d_bytes = static_cast<double>(large_bytes - small_bytes);
    const double d_us = std::max(1e-6, large_us - small_us);
    // slope = frac / B_bytes_per_us  =>  B_bytes_per_us = frac * d_bytes / d_us
    const double b_bytes_per_us = frac * d_bytes / d_us;
    m.bw_gbps = std::max(0.01, b_bytes_per_us / 1000.0);
    const double bw_term_small = frac * static_cast<double>(small_bytes) / b_bytes_per_us;
    m.alpha_us = std::max(0.05, (small_us - bw_term_small) / (2.0 * (n - 1.0)));
    return m;
  }
};

class Transport; // Forward declaration (internal transport abstraction)

/**
 * Rank communicator implementing clean-room collective communication primitives.
 *
 * Each rank holds one Communicator instance (either in its own OS process via
 * POSIX shared memory / TCP, or in its own thread via an InProcess shared arena).
 * All collectives are deadlock-free for arbitrary payload sizes via chunked
 * interleaved sendrecv progress over lock-free SPSC ring buffers.
 */
class Communicator {
 public:
  ~Communicator();
  Communicator(const Communicator&) = delete;
  Communicator& operator=(const Communicator&) = delete;
  Communicator(Communicator&&) noexcept;
  Communicator& operator=(Communicator&&) noexcept;

  /// Create a full in-process mesh of `world_size` communicators (ideal for threaded tests/TSan).
  static std::vector<std::unique_ptr<Communicator>> create_in_process_mesh(
      int world_size, size_t slot_bytes = 512 * 1024);

  /// Create a single rank communicator backed by POSIX shared memory (`shm_open` + `mmap`).
  static std::unique_ptr<Communicator> create_posix_shm(
      int rank,
      int world_size,
      const std::string& rendezvous_id,
      size_t slot_bytes = 512 * 1024);

  /// Create a single rank communicator backed by full-duplex POSIX TCP sockets.
  static std::unique_ptr<Communicator> create_tcp(
      int rank,
      int world_size,
      const std::string& host = "127.0.0.1",
      uint16_t base_port = 29500);

  /// Generic factory from CommConfig.
  static std::unique_ptr<Communicator> create(const CommConfig& config);

  /// Split this communicator into disjoint sub-communicators by `color`, ordered by `(key, rank)`.
  std::unique_ptr<Communicator> split(int color, int key = 0);

  [[nodiscard]] int rank() const noexcept { return rank_; }
  [[nodiscard]] int world_size() const noexcept { return world_size_; }
  [[nodiscard]] TransportKind transport_kind() const noexcept { return transport_kind_; }
  [[nodiscard]] const std::string& rendezvous_id() const noexcept { return rendezvous_id_; }
  [[nodiscard]] CommStats stats() const noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = {}; }
  void set_auto_crossover_bytes(size_t bytes) noexcept { auto_crossover_bytes_ = bytes; }

  // -------------------------------------------------------------------------
  // Synchronization & Point-to-Point primitives
  // -------------------------------------------------------------------------
  void barrier();
  void send(const void* buf, size_t bytes, int dst, uint32_t tag = 0);
  void recv(void* buf, size_t bytes, int src, uint32_t tag = 0);
  void sendrecv(
      const void* send_buf,
      size_t send_bytes,
      int dst,
      void* recv_buf,
      size_t recv_bytes,
      int src,
      uint32_t tag = 0);

  // -------------------------------------------------------------------------
  // Collective primitives
  // -------------------------------------------------------------------------

  /// Binomial Tree Broadcast of `bytes` from `root` to all ranks.
  void broadcast(void* buf, size_t bytes, int root = 0);

  /// In-place float32 AllReduce via Ring, Rabenseifner Halving-Doubling, or Binomial Tree.
  void all_reduce(
      float* buf,
      size_t count,
      ReduceOp op = ReduceOp::Sum,
      AllReduceAlgo algo = AllReduceAlgo::Auto);

  /// In-place float64 AllReduce via Ring, Rabenseifner Halving-Doubling, or Binomial Tree.
  void all_reduce_f64(
      double* buf,
      size_t count,
      ReduceOp op = ReduceOp::Sum,
      AllReduceAlgo algo = AllReduceAlgo::Auto);

  /**
   * ReduceScatter over `world_size * recv_count` float32 elements.
   * Rank `r` receives the reduced `r`-th shard `[r * recv_count, (r+1) * recv_count)`.
   */
  void reduce_scatter(
      const float* send_buf,
      float* recv_buf,
      size_t recv_count,
      ReduceOp op = ReduceOp::Sum,
      AllReduceAlgo algo = AllReduceAlgo::Ring);

  /**
   * AllGather: each rank supplies `send_bytes` and receives `world_size * send_bytes`
   * with rank `r`'s contribution placed at byte offset `r * send_bytes`.
   */
  void all_gather(
      const void* send_buf,
      void* recv_buf,
      size_t send_bytes,
      AllReduceAlgo algo = AllReduceAlgo::Ring);

  /**
   * Uniform MoE All-to-All: rank `r` sends slice `j` (`bytes_per_peer` bytes) to rank `j`
   * and receives rank `j`'s slice `r` into `recv_buf + j * bytes_per_peer`.
   */
  void all_to_all(const void* send_buf, void* recv_buf, size_t bytes_per_peer);

  /**
   * Variable-length MoE All-to-All-v for imbalanced expert token routing.
   * `send_counts[j]` / `send_displs[j]` specify byte count and byte offset sent to rank `j`.
   * `recv_counts[j]` / `recv_displs[j]` specify byte count and byte offset received from rank `j`.
   */
  void all_to_all_v(
      const void* send_buf,
      const size_t* send_counts,
      const size_t* send_displs,
      void* recv_buf,
      const size_t* recv_counts,
      const size_t* recv_displs);

  /// Deterministic, short (<= 24 chars) POSIX SHM name derived from a rendezvous ID.
  static std::string make_shm_name(const std::string& rendezvous_id);

  /// Unlink a POSIX SHM object by rendezvous ID (best-effort cleanup helper).
  static void unlink_posix_shm(const std::string& rendezvous_id);

 private:
  Communicator(
      int rank,
      int world_size,
      TransportKind kind,
      std::string rendezvous_id,
      size_t slot_bytes,
      size_t auto_crossover_bytes,
      std::shared_ptr<Transport> transport);

  template <typename T>
  void all_reduce_impl(T* buf, size_t count, ReduceOp op, AllReduceAlgo algo);

  template <typename T>
  void all_reduce_ring(T* buf, size_t count, ReduceOp op);

  template <typename T>
  void all_reduce_rabenseifner(T* buf, size_t count, ReduceOp op);

  template <typename T>
  void all_reduce_tree(T* buf, size_t count, ReduceOp op);

  int rank_ = 0;
  int world_size_ = 1;
  TransportKind transport_kind_ = TransportKind::PosixShm;
  std::string rendezvous_id_;
  size_t slot_bytes_ = 512 * 1024;
  size_t auto_crossover_bytes_ = 256 * 1024;
  std::shared_ptr<Transport> transport_;
  CommStats stats_{};
  uint64_t split_seq_ = 0;
  std::vector<uint8_t> scratch_;
};

} // namespace meshgrad

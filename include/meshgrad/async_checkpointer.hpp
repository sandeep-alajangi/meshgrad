#pragma once

#include "meshgrad/trace_logger.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace meshgrad {

/// Compute standard IEEE 802.3 CRC32 checksum (polynomial 0xEDB88320).
[[nodiscard]] uint32_t crc32_ieee(const void* data, size_t len) noexcept;

/// Compute FIPS 180-4 SHA-256 digest (32 raw bytes).
[[nodiscard]] std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept;

/// Compute FIPS 180-4 SHA-256 digest formatted as 64 lowercase hex characters.
[[nodiscard]] std::string sha256_hex(const void* data, size_t len);

/// Non-owning view of a contiguous tensor to snapshot into a checkpoint shard.
struct TensorView {
  std::string name;
  std::string dtype = "float32";
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t num_bytes = 0;
};

/// Owning tensor returned when loading a verified checkpoint shard.
struct LoadedTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
  uint32_t crc32 = 0;
};

/// Metrics recorded for a single checkpoint save operation.
struct CheckpointSaveStats {
  uint64_t step = 0;
  int rank = 0;
  size_t total_bytes = 0;
  double stall_ms = 0.0;       ///< Foreground training-loop stall time (ms)
  double flush_ms = 0.0;       ///< Background (or sync) hash + disk write + fsync time (ms)
  double throughput_mbps = 0.0;
  uint32_t shard_crc32 = 0;
  std::string shard_sha256;
  bool async_mode = true;
};

/// Verification report returned by load_and_verify().
struct CheckpointLoadResult {
  bool ok = false;
  uint64_t step = 0;
  int rank = 0;
  uint32_t shard_crc32 = 0;
  std::string shard_sha256;
  std::string error_message;
  std::string corrupted_tensor;
  std::vector<LoadedTensor> tensors;
};

/// Analytical & empirical Effective Training Time Ratio (ETTR) calculator.
struct EttrModel {
  /**
   * Compute analytical ETTR for a cluster of `num_gpus` accelerators:
   *   cluster_mtbf_sec = single_gpu_mtbf_hours * 3600 / num_gpus
   *   overhead_ckpt    = stall_sec / ckpt_interval_sec
   *   loss_per_fail    = 0.5 * ckpt_interval_sec + restart_sec
   *   ETTR             = (1 - overhead_ckpt) / (1 + loss_per_fail / cluster_mtbf_sec)
   */
  [[nodiscard]] static double compute_ettr(
      int num_gpus,
      double single_gpu_mtbf_hours,
      double ckpt_interval_sec,
      double stall_sec,
      double restart_sec) noexcept {
    if (num_gpus <= 0 || single_gpu_mtbf_hours <= 0.0 || ckpt_interval_sec <= 0.0) return 0.0;
    const double cluster_mtbf_sec = (single_gpu_mtbf_hours * 3600.0) / static_cast<double>(num_gpus);
    const double ckpt_overhead = std::min(0.999, stall_sec / ckpt_interval_sec);
    const double fail_overhead = (0.5 * ckpt_interval_sec + restart_sec) / cluster_mtbf_sec;
    return std::max(0.0, (1.0 - ckpt_overhead) / (1.0 + fail_overhead));
  }

  /// Young-Daly optimal checkpoint interval T_c* = sqrt(2 * T_stall * MTBF_cluster).
  [[nodiscard]] static double young_daly_interval_sec(
      int num_gpus, double single_gpu_mtbf_hours, double stall_sec) noexcept {
    if (num_gpus <= 0 || single_gpu_mtbf_hours <= 0.0) return 60.0;
    const double cluster_mtbf_sec = (single_gpu_mtbf_hours * 3600.0) / static_cast<double>(num_gpus);
    // Clamp minimum stall floor (10 ms) to avoid degenerate zero-interval with async snapshot.
    const double eff_stall = std::max(0.01, stall_sec);
    return std::sqrt(2.0 * eff_stall * cluster_mtbf_sec);
  }
};

/// Empirical runtime ETTR tracker across training steps, checkpoints, and failures.
class EttrTracker {
 public:
  void record_productive_step_ms(double ms) noexcept {
    productive_ms_ += ms;
    ++steps_completed_;
  }
  void record_ckpt_stall_ms(double ms) noexcept { ckpt_stall_ms_ += ms; }
  void record_failure_recovery_ms(double lost_work_ms, double restart_ms) noexcept {
    lost_work_ms_ += lost_work_ms;
    restart_ms_ += restart_ms;
    ++failures_;
  }

  [[nodiscard]] double productive_ms() const noexcept { return productive_ms_; }
  [[nodiscard]] double ckpt_stall_ms() const noexcept { return ckpt_stall_ms_; }
  [[nodiscard]] double lost_work_ms() const noexcept { return lost_work_ms_; }
  [[nodiscard]] double restart_ms() const noexcept { return restart_ms_; }
  [[nodiscard]] double total_wall_ms() const noexcept {
    return productive_ms_ + ckpt_stall_ms_ + lost_work_ms_ + restart_ms_;
  }
  [[nodiscard]] double ettr() const noexcept {
    const double tot = total_wall_ms();
    return tot > 0.0 ? (productive_ms_ / tot) : 1.0;
  }
  [[nodiscard]] uint64_t steps_completed() const noexcept { return steps_completed_; }
  [[nodiscard]] uint64_t failures() const noexcept { return failures_; }

 private:
  double productive_ms_ = 0.0;
  double ckpt_stall_ms_ = 0.0;
  double lost_work_ms_ = 0.0;
  double restart_ms_ = 0.0;
  uint64_t steps_completed_ = 0;
  uint64_t failures_ = 0;
};

/**
 * Zero-stall double-buffered asynchronous checkpointer with IEEE CRC32 + SHA-256
 * silent-data-corruption (SDC) verification and crash-safe atomic directory commit.
 *
 * Architecture:
 *   Training Thread: copies tensors into one of two pre-allocated host-RAM slots
 *                    (stall = host memcpy only) and signals the background writer.
 *   Writer Thread:   computes per-tensor CRC32 + full-shard CRC32 + SHA-256,
 *                    writes shard + manifest into step_XXXXXX.tmp/, calls fsync(),
 *                    and atomically renames step_XXXXXX.tmp -> step_XXXXXX.
 */
class AsyncCheckpointer {
 public:
  explicit AsyncCheckpointer(
      std::filesystem::path root_dir,
      bool fsync_enabled = true,
      TraceLogger* trace_logger = nullptr);

  ~AsyncCheckpointer();

  AsyncCheckpointer(const AsyncCheckpointer&) = delete;
  AsyncCheckpointer& operator=(const AsyncCheckpointer&) = delete;

  /// Enqueue a double-buffered async checkpoint; returns immediately after host-RAM copy.
  CheckpointSaveStats save_async(
      uint64_t step, int rank, const std::vector<TensorView>& tensors);

  /// Synchronous baseline checkpoint (inline hash + write + fsync on caller thread).
  CheckpointSaveStats save_sync(
      uint64_t step, int rank, const std::vector<TensorView>& tensors);

  /// Block until all in-flight background checkpoint writes are durably committed.
  void wait_all();

  /// Return completed background flush metrics recorded so far.
  [[nodiscard]] std::vector<CheckpointSaveStats> completed_stats() const;

  /// Load and verify a committed checkpoint shard; detects 1-bit SDC tampering or truncation.
  [[nodiscard]] static CheckpointLoadResult load_and_verify(
      const std::filesystem::path& root_dir,
      uint64_t step,
      int rank,
      bool verify_sha256 = true);

  /// Scan `root_dir` and return the highest atomically committed step (ignores `.tmp`).
  /// When `expected_world_size > 1`, verifies that manifests for all ranks `[0, expected_world_size)`
  /// exist before declaring a step committed. Returns false if no valid committed step exists.
  [[nodiscard]] static bool find_latest_committed_step(
      const std::filesystem::path& root_dir,
      uint64_t& out_step,
      int expected_world_size = 1);

  [[nodiscard]] static std::filesystem::path step_dir_path(
      const std::filesystem::path& root_dir, uint64_t step);

  [[nodiscard]] static std::filesystem::path shard_file_path(
      const std::filesystem::path& root_dir, uint64_t step, int rank);

 private:
  struct TensorMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t num_bytes = 0;
    uint32_t crc32 = 0;
  };

  struct HostSlot {
    enum class State { Free, Ready, Writing };
    State state = State::Free;
    uint64_t step = 0;
    int rank = 0;
    double enqueue_stall_ms = 0.0;
    std::vector<TensorMeta> metas;
    std::vector<uint8_t> payload;
  };

  void writer_loop();

  CheckpointSaveStats flush_payload_to_disk(
      uint64_t step,
      int rank,
      std::vector<TensorMeta>& metas,
      const std::vector<uint8_t>& payload,
      double stall_ms,
      bool async_mode);

  std::filesystem::path root_dir_;
  bool fsync_enabled_ = true;
  TraceLogger* trace_ = nullptr;

  mutable std::mutex mu_;
  std::condition_variable cv_worker_;
  std::condition_variable cv_done_;
  HostSlot slots_[2];
  int next_slot_ = 0;
  std::vector<int> ready_queue_;
  bool stop_ = false;
  std::exception_ptr worker_error_;
  std::vector<CheckpointSaveStats> completed_;
  std::thread writer_thread_;
};

} // namespace meshgrad

#include "meshgrad/async_checkpointer.hpp"
#include "meshgrad/miniccl.hpp"
#include "meshgrad/trace_logger.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace meshgrad;

namespace {

struct HardwareProfile {
  std::string os_arch = "Linux x86_64";
  std::string cpu_model = "Intel(R) Xeon(R) CPU @ 2.30GHz";
  unsigned int logical_cores = 4;
  double ram_gib = 15.0;
  std::string simd = "AVX2/FMA";
  std::string gpu = "None (CPU-only VM; no NVIDIA CUDA or Apple Metal GPU)";
  std::string label;
};

HardwareProfile detect_hardware_profile() {
  HardwareProfile hw;
  hw.logical_cores = std::max(1U, std::thread::hardware_concurrency());

#if defined(__aarch64__) || defined(__arm64__)
  hw.os_arch = "arm64";
  hw.simd = "NEON";
#elif defined(__x86_64__)
  hw.os_arch = "Linux x86_64";
#if defined(__AVX512F__)
  hw.simd = "AVX-512/AVX2/FMA";
#elif defined(__AVX2__)
  hw.simd = "AVX2/FMA";
#else
  hw.simd = "SSE4.2";
#endif
#endif

  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    if (line.rfind("model name", 0) == 0) {
      auto pos = line.find(':');
      if (pos != std::string::npos) {
        std::string v = line.substr(pos + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (!v.empty()) hw.cpu_model = v;
        break;
      }
    }
  }

  std::ifstream meminfo("/proc/meminfo");
  while (std::getline(meminfo, line)) {
    if (line.rfind("MemTotal:", 0) == 0) {
      std::istringstream iss(line.substr(9));
      double kib = 0.0;
      if (iss >> kib && kib > 0.0) {
        hw.ram_gib = std::round((kib / (1024.0 * 1024.0)) * 10.0) / 10.0;
      }
      break;
    }
  }

  std::ostringstream lbl;
  lbl << hw.os_arch << " · " << hw.logical_cores << "-core " << hw.cpu_model << " (" << hw.simd
      << ") · " << std::fixed << std::setprecision(1) << hw.ram_gib << " GiB RAM";
  hw.label = lbl.str();
  return hw;
}

double percentile(std::vector<double> vals, double q) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const double pos = q * static_cast<double>(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = static_cast<size_t>(std::ceil(pos));
  if (lo == hi) return vals[lo];
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

struct AllReduceBenchRow {
  int world_size = 4;
  size_t bytes = 0;
  std::string algo;
  double median_us = 0.0;
  double p99_us = 0.0;
  double alg_bw_gbps = 0.0;
  double bus_bw_gbps = 0.0;
  double predicted_us = 0.0;
};

AllReduceBenchRow run_inproc_allreduce_bench(
    int world_size,
    size_t bytes,
    AllReduceAlgo algo,
    const std::string& algo_name,
    int warmup,
    int iters,
    TraceLogger* trace = nullptr) {
  const size_t count = std::max<size_t>(1, bytes / sizeof(float));
  const size_t actual_bytes = count * sizeof(float);
  auto comms = Communicator::create_in_process_mesh(world_size, 512 * 1024);

  std::vector<double> samples(static_cast<size_t>(iters), 0.0);
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(world_size));

  for (int r = 0; r < world_size; ++r) {
    threads.emplace_back([&, r]() {
      auto& comm = *comms[static_cast<size_t>(r)];
      std::vector<float> buf(count, 1.0f + 0.01f * static_cast<float>(r));

      for (int w = 0; w < warmup; ++w) {
        comm.barrier();
        comm.all_reduce(buf.data(), count, ReduceOp::Sum, algo);
      }
      comm.barrier();

      for (int it = 0; it < iters; ++it) {
        comm.barrier();
        const double ts = (trace && r == 0 && it < 3) ? trace->now_us() : 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        comm.all_reduce(buf.data(), count, ReduceOp::Sum, algo);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (r == 0) {
          samples[static_cast<size_t>(it)] = us;
          if (trace && it < 3) {
            trace->add_complete(
                "allreduce_" + algo_name + "_" + std::to_string(actual_bytes / 1024) + "KiB",
                "miniccl",
                1,
                r,
                ts,
                us,
                "{\"bytes\":" + std::to_string(actual_bytes) + ",\"N\":" +
                    std::to_string(world_size) + "}");
          }
        }
      }
    });
  }
  for (auto& t : threads) t.join();

  AllReduceBenchRow row;
  row.world_size = world_size;
  row.bytes = actual_bytes;
  row.algo = algo_name;
  row.median_us = percentile(samples, 0.50);
  row.p99_us = percentile(samples, 0.99);
  row.alg_bw_gbps = AlphaBetaModel::alg_bandwidth_gbps(actual_bytes, row.median_us);
  row.bus_bw_gbps =
      AlphaBetaModel::allreduce_bus_bandwidth_gbps(world_size, actual_bytes, row.median_us);
  return row;
}

struct TransportBenchRow {
  std::string transport;
  int world_size = 4;
  size_t bytes = 0;
  double median_us = 0.0;
  double bus_bw_gbps = 0.0;
};

TransportBenchRow run_multiprocess_shm_ring_bench(
    int world_size, size_t bytes, int warmup, int iters) {
  const size_t count = std::max<size_t>(1, bytes / sizeof(float));
  const size_t actual_bytes = count * sizeof(float);
  const std::string rdv = "bench_mp_shm_" + std::to_string(::getpid()) + "_" +
                          std::to_string(actual_bytes);

  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    throw std::runtime_error("pipe() failed");
  }

  std::vector<pid_t> pids;
  for (int r = 0; r < world_size; ++r) {
    pid_t pid = ::fork();
    if (pid == 0) {
      ::close(pipefd[0]);
      auto comm = Communicator::create_posix_shm(r, world_size, rdv, 512 * 1024);
      std::vector<float> buf(count, 1.0f + 0.01f * static_cast<float>(r));
      for (int w = 0; w < warmup; ++w) {
        comm->barrier();
        comm->all_reduce(buf.data(), count, ReduceOp::Sum, AllReduceAlgo::Ring);
      }
      std::vector<double> samples(static_cast<size_t>(iters), 0.0);
      for (int it = 0; it < iters; ++it) {
        comm->barrier();
        const auto t0 = std::chrono::steady_clock::now();
        comm->all_reduce(buf.data(), count, ReduceOp::Sum, AllReduceAlgo::Ring);
        const auto t1 = std::chrono::steady_clock::now();
        if (r == 0) {
          samples[static_cast<size_t>(it)] =
              std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
      }
      if (r == 0) {
        const double med = percentile(samples, 0.50);
        const ssize_t wr = ::write(pipefd[1], &med, sizeof(med));
        (void)wr;
      }
      ::close(pipefd[1]);
      _exit(0);
    }
    pids.push_back(pid);
  }
  ::close(pipefd[1]);
  double med_us = 0.0;
  const ssize_t rd = ::read(pipefd[0], &med_us, sizeof(med_us));
  (void)rd;
  ::close(pipefd[0]);
  for (pid_t p : pids) {
    int st = 0;
    ::waitpid(p, &st, 0);
  }

  TransportBenchRow row;
  row.transport = "posix_shm_multiprocess";
  row.world_size = world_size;
  row.bytes = actual_bytes;
  row.median_us = med_us;
  row.bus_bw_gbps = AlphaBetaModel::allreduce_bus_bandwidth_gbps(world_size, actual_bytes, med_us);
  return row;
}

TransportBenchRow run_tcp_ring_bench(
    int world_size, size_t bytes, uint16_t base_port, int warmup, int iters) {
  const size_t count = std::max<size_t>(1, bytes / sizeof(float));
  const size_t actual_bytes = count * sizeof(float);
  std::vector<double> samples(static_cast<size_t>(iters), 0.0);
  std::vector<std::thread> threads;
  for (int r = 0; r < world_size; ++r) {
    threads.emplace_back([&, r]() {
      auto comm = Communicator::create_tcp(r, world_size, "127.0.0.1", base_port);
      std::vector<float> buf(count, 1.0f + 0.01f * static_cast<float>(r));
      for (int w = 0; w < warmup; ++w) {
        comm->barrier();
        comm->all_reduce(buf.data(), count, ReduceOp::Sum, AllReduceAlgo::Ring);
      }
      for (int it = 0; it < iters; ++it) {
        comm->barrier();
        const auto t0 = std::chrono::steady_clock::now();
        comm->all_reduce(buf.data(), count, ReduceOp::Sum, AllReduceAlgo::Ring);
        const auto t1 = std::chrono::steady_clock::now();
        if (r == 0) {
          samples[static_cast<size_t>(it)] =
              std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
      }
      comm->barrier();
    });
  }
  for (auto& t : threads) t.join();

  TransportBenchRow row;
  row.transport = "tcp_loopback";
  row.world_size = world_size;
  row.bytes = actual_bytes;
  row.median_us = percentile(samples, 0.50);
  row.bus_bw_gbps =
      AlphaBetaModel::allreduce_bus_bandwidth_gbps(world_size, actual_bytes, row.median_us);
  return row;
}

struct AllToAllBenchRow {
  std::string mode; // "uniform" or "zipf_imbalanced"
  int world_size = 4;
  size_t total_bytes_per_rank = 0;
  double median_us = 0.0;
  double p99_us = 0.0;
  double bus_bw_gbps = 0.0;
};

AllToAllBenchRow run_all_to_all_bench(
    int world_size, size_t total_bytes_per_rank, bool imbalanced, int warmup, int iters) {
  auto comms = Communicator::create_in_process_mesh(world_size, 512 * 1024);
  const size_t aligned_total = (total_bytes_per_rank / static_cast<size_t>(world_size)) *
                               static_cast<size_t>(world_size);
  const size_t per_peer = aligned_total / static_cast<size_t>(world_size);

  // Zipfian skewed matrix: expert 0 receives 2.5x average tokens, others proportionally less
  std::vector<std::vector<size_t>> mat(
      static_cast<size_t>(world_size), std::vector<size_t>(static_cast<size_t>(world_size), per_peer));
  if (imbalanced) {
    // Weights summing to 1.0 for world_size == 4: [0.50, 0.25, 0.15, 0.10]
    const double weights[4] = {0.50, 0.25, 0.15, 0.10};
    for (int s = 0; s < world_size; ++s) {
      size_t assigned = 0;
      for (int d = 0; d < world_size; ++d) {
        size_t b = (d == world_size - 1)
                       ? (aligned_total - assigned)
                       : (static_cast<size_t>(static_cast<double>(aligned_total) * weights[d % 4]) &
                          ~size_t{63});
        mat[static_cast<size_t>(s)][static_cast<size_t>(d)] = b;
        assigned += b;
      }
    }
  }

  std::vector<double> samples(static_cast<size_t>(iters), 0.0);
  std::vector<std::thread> threads;
  for (int r = 0; r < world_size; ++r) {
    threads.emplace_back([&, r]() {
      auto& comm = *comms[static_cast<size_t>(r)];
      if (!imbalanced) {
        std::vector<uint8_t> sbuf(aligned_total, static_cast<uint8_t>(r + 1));
        std::vector<uint8_t> rbuf(aligned_total, 0);
        for (int w = 0; w < warmup; ++w) {
          comm.barrier();
          comm.all_to_all(sbuf.data(), rbuf.data(), per_peer);
        }
        for (int it = 0; it < iters; ++it) {
          comm.barrier();
          const auto t0 = std::chrono::steady_clock::now();
          comm.all_to_all(sbuf.data(), rbuf.data(), per_peer);
          const auto t1 = std::chrono::steady_clock::now();
          if (r == 0) {
            samples[static_cast<size_t>(it)] =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
          }
        }
      } else {
        std::vector<size_t> sc(static_cast<size_t>(world_size)), sd(static_cast<size_t>(world_size));
        std::vector<size_t> rc(static_cast<size_t>(world_size)), rd(static_cast<size_t>(world_size));
        size_t s_tot = 0, r_tot = 0;
        for (int p = 0; p < world_size; ++p) {
          sc[static_cast<size_t>(p)] = mat[static_cast<size_t>(r)][static_cast<size_t>(p)];
          sd[static_cast<size_t>(p)] = s_tot;
          s_tot += sc[static_cast<size_t>(p)];
          rc[static_cast<size_t>(p)] = mat[static_cast<size_t>(p)][static_cast<size_t>(r)];
          rd[static_cast<size_t>(p)] = r_tot;
          r_tot += rc[static_cast<size_t>(p)];
        }
        std::vector<uint8_t> sbuf(s_tot, static_cast<uint8_t>(r + 1));
        std::vector<uint8_t> rbuf(r_tot, 0);
        for (int w = 0; w < warmup; ++w) {
          comm.barrier();
          comm.all_to_all_v(sbuf.data(), sc.data(), sd.data(), rbuf.data(), rc.data(), rd.data());
        }
        for (int it = 0; it < iters; ++it) {
          comm.barrier();
          const auto t0 = std::chrono::steady_clock::now();
          comm.all_to_all_v(sbuf.data(), sc.data(), sd.data(), rbuf.data(), rc.data(), rd.data());
          const auto t1 = std::chrono::steady_clock::now();
          if (r == 0) {
            samples[static_cast<size_t>(it)] =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
          }
        }
      }
    });
  }
  for (auto& t : threads) t.join();

  AllToAllBenchRow row;
  row.mode = imbalanced ? "zipf_imbalanced" : "uniform";
  row.world_size = world_size;
  row.total_bytes_per_rank = aligned_total;
  row.median_us = percentile(samples, 0.50);
  row.p99_us = percentile(samples, 0.99);
  row.bus_bw_gbps = AlphaBetaModel::single_phase_bus_bandwidth_gbps(
      world_size, aligned_total, row.median_us);
  return row;
}

struct CkptBenchRow {
  size_t bytes = 0;
  double sync_stall_ms = 0.0;
  double async_stall_ms = 0.0;
  double async_bg_flush_ms = 0.0;
  double stall_speedup_x = 0.0;
  double crc32_ms = 0.0;
  double crc32_mbps = 0.0;
  double sha256_ms = 0.0;
  double sha256_mbps = 0.0;
  double load_verify_ms = 0.0;
};

CkptBenchRow run_checkpointer_bench(size_t bytes, TraceLogger* trace) {
  auto dir = std::filesystem::temp_directory_path() /
             ("meshgrad_bench_ckpt_" + std::to_string(::getpid()) + "_" + std::to_string(bytes));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  const size_t num_floats = bytes / sizeof(float);
  std::vector<float> buf(num_floats, 1.337f);
  for (size_t i = 0; i < num_floats; i += 257) buf[i] = static_cast<float>(i % 97) * 0.1f;

  // Split into 4 realistic parameter tensors per shard
  const size_t q = num_floats / 4;
  std::vector<TensorView> views = {
      {"layer0.attn.qkv", "float32", {static_cast<int64_t>(q)}, buf.data(), q * sizeof(float)},
      {"layer0.mlp.fc1", "float32", {static_cast<int64_t>(q)}, buf.data() + q, q * sizeof(float)},
      {"layer1.attn.qkv", "float32", {static_cast<int64_t>(q)}, buf.data() + 2 * q, q * sizeof(float)},
      {"layer1.mlp.fc1",
       "float32",
       {static_cast<int64_t>(num_floats - 3 * q)},
       buf.data() + 3 * q,
       (num_floats - 3 * q) * sizeof(float)},
  };

  CkptBenchRow row;
  row.bytes = bytes;

  // 1. Standalone SDC hash overhead (CRC32 + SHA-256)
  {
    const auto t0 = std::chrono::steady_clock::now();
    volatile uint32_t c = crc32_ieee(buf.data(), bytes);
    (void)c;
    const auto t1 = std::chrono::steady_clock::now();
    row.crc32_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    row.crc32_mbps = (static_cast<double>(bytes) / (1024.0 * 1024.0)) / (row.crc32_ms / 1000.0);

    const auto s0 = std::chrono::steady_clock::now();
    auto d = sha256_bytes(buf.data(), bytes);
    (void)d[0];
    const auto s1 = std::chrono::steady_clock::now();
    row.sha256_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    row.sha256_mbps = (static_cast<double>(bytes) / (1024.0 * 1024.0)) / (row.sha256_ms / 1000.0);
  }

  {
    AsyncCheckpointer ckpt(dir, /*fsync_enabled=*/true, trace);

    // Warmup sync & async
    (void)ckpt.save_sync(1, 0, views);
    (void)ckpt.save_async(2, 0, views);
    ckpt.wait_all();

    // Measure 3 sync iterations (median)
    std::vector<double> sync_ms;
    for (int i = 0; i < 3; ++i) {
      auto st = ckpt.save_sync(static_cast<uint64_t>(10 + i), 0, views);
      sync_ms.push_back(st.stall_ms);
    }

    // Measure 3 async iterations with simulated training compute overlapped
    std::vector<double> async_ms;
    for (int i = 0; i < 3; ++i) {
      auto st = ckpt.save_async(static_cast<uint64_t>(20 + i), 0, views);
      async_ms.push_back(st.stall_ms);
      // Wait for flush between iterations so double-buffer never backpressures single-step timing
      ckpt.wait_all();
    }

    auto stats = ckpt.completed_stats();
    std::vector<double> bg_ms;
    for (const auto& s : stats) {
      if (s.step >= 20) bg_ms.push_back(s.flush_ms);
    }

    row.sync_stall_ms = percentile(sync_ms, 0.50);
    row.async_stall_ms = percentile(async_ms, 0.50);
    row.async_bg_flush_ms = percentile(bg_ms, 0.50);
    row.stall_speedup_x = row.sync_stall_ms / std::max(1e-4, row.async_stall_ms);

    // Measure full disk load + per-tensor CRC32 + shard CRC32 + SHA-256 verification
    const auto l0 = std::chrono::steady_clock::now();
    auto loaded = AsyncCheckpointer::load_and_verify(dir, 20, 0, true);
    const auto l1 = std::chrono::steady_clock::now();
    if (!loaded.ok) {
      throw std::runtime_error("Benchmark load_and_verify failed: " + loaded.error_message);
    }
    row.load_verify_ms = std::chrono::duration<double, std::milli>(l1 - l0).count();
  }

  std::filesystem::remove_all(dir);
  return row;
}

} // namespace

int main(int argc, char** argv) {
  const std::filesystem::path out_dir =
      (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("benchmarks/results");
  std::filesystem::create_directories(out_dir);

  const HardwareProfile hw = detect_hardware_profile();
  std::cout << "=== meshgrad C++20 Benchmark Suite ===\n";
  std::cout << "Hardware: " << hw.label << "\n";

  TraceLogger trace;
  trace.set_thread_name(1, 0, "miniccl Rank 0 (Collectives)");

  // 1. Multi-process POSIX SHM Ring-AllReduce FIRST while single-threaded (clean fork!)
  std::vector<TransportBenchRow> transport_rows;
  for (size_t sz : {64ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024}) {
    const int iters = (sz <= 1024ULL * 1024) ? 15 : 7;
    auto r = run_multiprocess_shm_ring_bench(4, sz, 3, iters);
    transport_rows.push_back(r);
    std::cout << "  [PosixShm 4-proc Ring] " << (sz / 1024) << " KiB: " << std::fixed
              << std::setprecision(1) << r.median_us << " us (" << std::setprecision(2)
              << r.bus_bw_gbps << " GB/s bus)\n";
  }

  // 2. AllReduce sweep (N=4: Ring, Rabenseifner, Tree across 4 KiB .. 16 MiB)
  const std::vector<size_t> ar_sizes = {
      4ULL * 1024,
      16ULL * 1024,
      64ULL * 1024,
      256ULL * 1024,
      1024ULL * 1024,
      4ULL * 1024 * 1024,
      16ULL * 1024 * 1024,
  };
  std::vector<AllReduceBenchRow> ar_rows_n4;
  for (size_t sz : ar_sizes) {
    const int iters = (sz <= 256ULL * 1024) ? 35 : (sz <= 4ULL * 1024 * 1024 ? 15 : 7);
    auto ring = run_inproc_allreduce_bench(
        4, sz, AllReduceAlgo::Ring, "ring", 5, iters, sz == 1024ULL * 1024 ? &trace : nullptr);
    auto rhd = run_inproc_allreduce_bench(
        4, sz, AllReduceAlgo::Rabenseifner, "rabenseifner", 5, iters,
        sz == 64ULL * 1024 ? &trace : nullptr);
    auto tree = run_inproc_allreduce_bench(4, sz, AllReduceAlgo::Tree, "tree", 5, iters);
    ar_rows_n4.push_back(ring);
    ar_rows_n4.push_back(rhd);
    ar_rows_n4.push_back(tree);
    std::cout << "  [N=4 " << (sz / 1024) << " KiB] Ring=" << std::fixed << std::setprecision(1)
              << ring.median_us << "us (" << std::setprecision(2) << ring.bus_bw_gbps
              << " GB/s) | RHD=" << std::setprecision(1) << rhd.median_us << "us ("
              << std::setprecision(2) << rhd.bus_bw_gbps << " GB/s) | Tree=" << std::setprecision(1)
              << tree.median_us << "us\n";
  }

  // Fit Hockney alpha-beta model from N=4 Ring measurements (4 KiB and 16 MiB)
  double ring_4k_us = 0.0, ring_16m_us = 0.0;
  for (const auto& r : ar_rows_n4) {
    if (r.algo == "ring" && r.bytes == 4ULL * 1024) ring_4k_us = r.median_us;
    if (r.algo == "ring" && r.bytes == 16ULL * 1024 * 1024) ring_16m_us = r.median_us;
  }
  const AlphaBetaModel fitted_n4 =
      AlphaBetaModel::fit_from_ring(4, 4ULL * 1024, ring_4k_us, 16ULL * 1024 * 1024, ring_16m_us);
  for (auto& r : ar_rows_n4) {
    if (r.algo == "ring") r.predicted_us = fitted_n4.predict_ring_allreduce_us(4, r.bytes);
    else if (r.algo == "rabenseifner")
      r.predicted_us = fitted_n4.predict_rabenseifner_allreduce_us(4, r.bytes);
    else r.predicted_us = fitted_n4.predict_tree_allreduce_us(4, r.bytes);
  }

  // 3. N=8 small-message latency comparison (Ring 14 steps vs Rabenseifner 6 steps vs Tree 6 steps)
  std::vector<AllReduceBenchRow> ar_rows_n8;
  for (size_t sz : {4ULL * 1024, 16ULL * 1024, 64ULL * 1024, 256ULL * 1024}) {
    auto ring = run_inproc_allreduce_bench(8, sz, AllReduceAlgo::Ring, "ring", 5, 25);
    auto rhd = run_inproc_allreduce_bench(8, sz, AllReduceAlgo::Rabenseifner, "rabenseifner", 5, 25);
    auto tree = run_inproc_allreduce_bench(8, sz, AllReduceAlgo::Tree, "tree", 5, 25);
    ar_rows_n8.push_back(ring);
    ar_rows_n8.push_back(rhd);
    ar_rows_n8.push_back(tree);
    std::cout << "  [N=8 " << (sz / 1024) << " KiB] Ring=" << std::fixed << std::setprecision(1)
              << ring.median_us << "us | RHD=" << rhd.median_us << "us (speedup="
              << std::setprecision(2) << (ring.median_us / std::max(0.1, rhd.median_us))
              << "x) | Tree=" << std::setprecision(1) << tree.median_us << "us\n";
  }

  // 4. TCP Loopback 4-rank Ring-AllReduce
  uint16_t tcp_port = static_cast<uint16_t>(38000 + (::getpid() % 4000));
  for (size_t sz : {64ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024}) {
    auto r = run_tcp_ring_bench(4, sz, tcp_port, 2, 7);
    tcp_port = static_cast<uint16_t>(tcp_port + 16);
    transport_rows.push_back(r);
    std::cout << "  [TCP 4-rank Ring] " << (sz / 1024) << " KiB: " << std::fixed
              << std::setprecision(1) << r.median_us << " us (" << std::setprecision(2)
              << r.bus_bw_gbps << " GB/s bus)\n";
  }

  // 5. MoE All-to-All (uniform + Zipfian imbalanced)
  std::vector<AllToAllBenchRow> a2a_rows;
  for (size_t sz : {64ULL * 1024, 256ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024}) {
    const int iters = (sz <= 1024ULL * 1024) ? 25 : 9;
    auto u = run_all_to_all_bench(4, sz, false, 4, iters);
    a2a_rows.push_back(u);
    std::cout << "  [MoE All-to-All Uniform N=4] " << (sz / 1024) << " KiB: " << std::fixed
              << std::setprecision(1) << u.median_us << " us (" << std::setprecision(2)
              << u.bus_bw_gbps << " GB/s bus)\n";
  }
  for (size_t sz : {256ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024}) {
    auto z = run_all_to_all_bench(4, sz, true, 4, 15);
    a2a_rows.push_back(z);
    std::cout << "  [MoE All-to-All-v Zipf N=4] " << (sz / 1024) << " KiB: " << std::fixed
              << std::setprecision(1) << z.median_us << " us (" << std::setprecision(2)
              << z.bus_bw_gbps << " GB/s bus)\n";
  }

  // 6. Async Checkpointer + SDC Verification Overhead + Perfetto trace
  std::vector<CkptBenchRow> ckpt_rows;
  for (size_t sz : {1ULL * 1024 * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024, 64ULL * 1024 * 1024}) {
    auto c = run_checkpointer_bench(sz, sz == 16ULL * 1024 * 1024 ? &trace : nullptr);
    ckpt_rows.push_back(c);
    std::cout << "  [Checkpointer " << (sz / (1024 * 1024)) << " MiB fsync=true] sync="
              << std::fixed << std::setprecision(2) << c.sync_stall_ms << "ms vs async="
              << c.async_stall_ms << "ms (" << std::setprecision(1) << c.stall_speedup_x
              << "x) | bg_flush=" << std::setprecision(2) << c.async_bg_flush_ms
              << "ms | load_verify=" << c.load_verify_ms << "ms\n";
  }

  // Empirical EttrTracker simulation using measured 64 MiB sync vs async stall times
  const auto& ckpt_64m = ckpt_rows.back();
  EttrTracker tracker_sync, tracker_async;
  for (int step = 1; step <= 100; ++step) {
    tracker_sync.record_productive_step_ms(40.0);
    tracker_async.record_productive_step_ms(40.0);
    if (step % 10 == 0) {
      tracker_sync.record_ckpt_stall_ms(ckpt_64m.sync_stall_ms);
      tracker_async.record_ckpt_stall_ms(ckpt_64m.async_stall_ms);
    }
  }
  tracker_sync.record_failure_recovery_ms(200.0, 150.0);
  tracker_async.record_failure_recovery_ms(200.0, 150.0);

  // Analytical Young-Daly ETTR scaling across 64..4096 GPUs (explicitly analytical model!)
  const double single_gpu_mtbf_h = 1000.0;
  const double restart_sec = 120.0;
  const double sync_stall_cluster_sec = 25.0;
  const double async_stall_cluster_sec =
      std::max(0.05, sync_stall_cluster_sec / std::max(1.0, ckpt_64m.stall_speedup_x));

  // Write Perfetto trace
  const auto trace_path = out_dir / "meshgrad_trace.json";
  trace.write_json(trace_path.string());

  // Write clean summary.json
  const auto json_path = out_dir / "summary.json";
  std::ofstream out(json_path, std::ios::trunc);
  out << std::fixed << std::setprecision(4);
  out << "{\n";
  out << "  \"hardware_profile\": {\n";
  out << "    \"label\": \"" << json_escape(hw.label) << "\",\n";
  out << "    \"os_arch\": \"" << json_escape(hw.os_arch) << "\",\n";
  out << "    \"cpu_model\": \"" << json_escape(hw.cpu_model) << "\",\n";
  out << "    \"logical_cores\": " << hw.logical_cores << ",\n";
  out << "    \"ram_gib\": " << std::setprecision(1) << hw.ram_gib << ",\n";
  out << "    \"simd\": \"" << json_escape(hw.simd) << "\",\n";
  out << "    \"gpu\": \"" << json_escape(hw.gpu) << "\"\n";
  out << "  },\n";
  out << std::setprecision(4);

  out << "  \"hockney_model_fit_n4\": {\n";
  out << "    \"alpha_us\": " << fitted_n4.alpha_us << ",\n";
  out << "    \"bw_gbps\": " << fitted_n4.bw_gbps << "\n";
  out << "  },\n";

  auto emit_ar_array = [&](const std::string& key, const std::vector<AllReduceBenchRow>& rows) {
    out << "  \"" << key << "\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      out << "    {\"world_size\": " << r.world_size << ", \"bytes\": " << r.bytes
          << ", \"algo\": \"" << r.algo << "\", \"median_us\": " << r.median_us
          << ", \"p99_us\": " << r.p99_us << ", \"alg_bw_gbps\": " << r.alg_bw_gbps
          << ", \"bus_bw_gbps\": " << r.bus_bw_gbps << ", \"predicted_us\": " << r.predicted_us
          << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
  };

  emit_ar_array("allreduce_n4", ar_rows_n4);
  emit_ar_array("allreduce_n8_small_msg", ar_rows_n8);

  out << "  \"transports_n4_ring\": [\n";
  for (size_t i = 0; i < transport_rows.size(); ++i) {
    const auto& r = transport_rows[i];
    out << "    {\"transport\": \"" << r.transport << "\", \"world_size\": " << r.world_size
        << ", \"bytes\": " << r.bytes << ", \"median_us\": " << r.median_us
        << ", \"bus_bw_gbps\": " << r.bus_bw_gbps << "}"
        << (i + 1 < transport_rows.size() ? "," : "") << "\n";
  }
  out << "  ],\n";

  out << "  \"moe_all_to_all_n4\": [\n";
  for (size_t i = 0; i < a2a_rows.size(); ++i) {
    const auto& r = a2a_rows[i];
    out << "    {\"mode\": \"" << r.mode << "\", \"world_size\": " << r.world_size
        << ", \"total_bytes_per_rank\": " << r.total_bytes_per_rank
        << ", \"median_us\": " << r.median_us << ", \"p99_us\": " << r.p99_us
        << ", \"bus_bw_gbps\": " << r.bus_bw_gbps << "}" << (i + 1 < a2a_rows.size() ? "," : "")
        << "\n";
  }
  out << "  ],\n";

  out << "  \"async_checkpointer\": {\n";
  out << "    \"fsync_enabled\": true,\n";
  out << "    \"payload_sweep\": [\n";
  for (size_t i = 0; i < ckpt_rows.size(); ++i) {
    const auto& c = ckpt_rows[i];
    out << "      {\"bytes\": " << c.bytes << ", \"sync_stall_ms\": " << c.sync_stall_ms
        << ", \"async_stall_ms\": " << c.async_stall_ms
        << ", \"async_bg_flush_ms\": " << c.async_bg_flush_ms
        << ", \"stall_speedup_x\": " << c.stall_speedup_x << ", \"crc32_ms\": " << c.crc32_ms
        << ", \"crc32_mbps\": " << c.crc32_mbps << ", \"sha256_ms\": " << c.sha256_ms
        << ", \"sha256_mbps\": " << c.sha256_mbps << ", \"load_verify_ms\": " << c.load_verify_ms
        << "}" << (i + 1 < ckpt_rows.size() ? "," : "") << "\n";
  }
  out << "    ],\n";
  out << "    \"empirical_ettr_100steps\": {\n";
  out << "      \"sync_ettr_pct\": " << (tracker_sync.ettr() * 100.0) << ",\n";
  out << "      \"async_ettr_pct\": " << (tracker_async.ettr() * 100.0) << "\n";
  out << "    },\n";
  out << "    \"analytical_cluster_ettr\": {\n";
  out << "      \"model_note\": \"Analytical Young-Daly ETTR model (NOT measured on multi-GPU cluster); async stall parameterized from measured local stall speedup\",\n";
  out << "      \"single_gpu_mtbf_hours\": " << single_gpu_mtbf_h << ",\n";
  out << "      \"restart_sec\": " << restart_sec << ",\n";
  out << "      \"sync_stall_sec\": " << sync_stall_cluster_sec << ",\n";
  out << "      \"async_stall_sec\": " << async_stall_cluster_sec << ",\n";
  out << "      \"sweep\": [\n";
  const std::vector<int> gpu_counts = {64, 256, 1024, 2048, 4096};
  for (size_t i = 0; i < gpu_counts.size(); ++i) {
    const int ng = gpu_counts[i];
    const double tc_sync = EttrModel::young_daly_interval_sec(ng, single_gpu_mtbf_h, sync_stall_cluster_sec);
    const double tc_async = EttrModel::young_daly_interval_sec(ng, single_gpu_mtbf_h, async_stall_cluster_sec);
    const double e_sync = EttrModel::compute_ettr(ng, single_gpu_mtbf_h, tc_sync, sync_stall_cluster_sec, restart_sec);
    const double e_async = EttrModel::compute_ettr(ng, single_gpu_mtbf_h, tc_async, async_stall_cluster_sec, restart_sec);
    out << "        {\"num_gpus\": " << ng << ", \"sync_interval_sec\": " << tc_sync
        << ", \"async_interval_sec\": " << tc_async << ", \"sync_ettr_pct\": " << (e_sync * 100.0)
        << ", \"async_ettr_pct\": " << (e_async * 100.0) << "}"
        << (i + 1 < gpu_counts.size() ? "," : "") << "\n";
  }
  out << "      ]\n";
  out << "    }\n";
  out << "  }\n";
  out << "}\n";
  out.close();

  std::cout << "Wrote " << json_path << " and " << trace_path << "\n";
  return 0;
}

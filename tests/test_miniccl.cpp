#include "meshgrad/miniccl.hpp"
#include "meshgrad/miniccl_c.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace meshgrad;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n";    \
      ++g_failures;                                                                        \
    }                                                                                      \
  } while (0)

template <typename Fn>
void run_threaded_mesh(int world_size, size_t slot_bytes, Fn&& fn) {
  auto comms = Communicator::create_in_process_mesh(world_size, slot_bytes);
  std::vector<std::thread> threads;
  std::vector<std::exception_ptr> errs(static_cast<size_t>(world_size));
  threads.reserve(static_cast<size_t>(world_size));
  for (int r = 0; r < world_size; ++r) {
    threads.emplace_back([&, r]() {
      try {
        fn(*comms[static_cast<size_t>(r)]);
      } catch (...) {
        errs[static_cast<size_t>(r)] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int r = 0; r < world_size; ++r) {
    if (errs[static_cast<size_t>(r)]) std::rethrow_exception(errs[static_cast<size_t>(r)]);
  }
}

void test_allreduce_equivalence(int world_size, size_t count, size_t slot_bytes = 32 * 1024) {
  std::vector<std::vector<float>> inputs(static_cast<size_t>(world_size), std::vector<float>(count));
  std::vector<double> expected_sum(count, 0.0);
  std::vector<float> expected_max(count, -1e30f);
  std::vector<float> expected_min(count, 1e30f);

  for (int r = 0; r < world_size; ++r) {
    std::mt19937 rng(static_cast<uint32_t>(1000 + r * 37 + count));
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    for (size_t i = 0; i < count; ++i) {
      float v = dist(rng);
      inputs[static_cast<size_t>(r)][i] = v;
      expected_sum[i] += static_cast<double>(v);
      expected_max[i] = std::max(expected_max[i], v);
      expected_min[i] = std::min(expected_min[i], v);
    }
  }

  const AllReduceAlgo algos[] = {
      AllReduceAlgo::Ring, AllReduceAlgo::Rabenseifner, AllReduceAlgo::Tree};

  for (AllReduceAlgo algo : algos) {
    std::vector<std::vector<float>> out_sum(static_cast<size_t>(world_size));
    std::vector<std::vector<float>> out_avg(static_cast<size_t>(world_size));
    std::vector<std::vector<float>> out_max(static_cast<size_t>(world_size));

    run_threaded_mesh(world_size, slot_bytes, [&](Communicator& comm) {
      const size_t r = static_cast<size_t>(comm.rank());

      auto buf = inputs[r];
      comm.all_reduce(buf.data(), buf.size(), ReduceOp::Sum, algo);
      out_sum[r] = std::move(buf);

      auto buf_avg = inputs[r];
      comm.all_reduce(buf_avg.data(), buf_avg.size(), ReduceOp::Avg, algo);
      out_avg[r] = std::move(buf_avg);

      auto buf_max = inputs[r];
      comm.all_reduce(buf_max.data(), buf_max.size(), ReduceOp::Max, algo);
      out_max[r] = std::move(buf_max);
    });

    double max_err_sum = 0.0;
    double max_err_avg = 0.0;
    double max_err_max = 0.0;
    for (int r = 0; r < world_size; ++r) {
      for (size_t i = 0; i < count; ++i) {
        max_err_sum = std::max(
            max_err_sum, std::abs(static_cast<double>(out_sum[static_cast<size_t>(r)][i]) - expected_sum[i]));
        max_err_avg = std::max(
            max_err_avg,
            std::abs(
                static_cast<double>(out_avg[static_cast<size_t>(r)][i]) -
                expected_sum[i] / static_cast<double>(world_size)));
        max_err_max = std::max(
            max_err_max,
            static_cast<double>(std::abs(out_max[static_cast<size_t>(r)][i] - expected_max[i])));
      }
    }
    CHECK(max_err_sum < 1e-5, "AllReduce Sum max_err=" + std::to_string(max_err_sum));
    CHECK(max_err_avg < 1e-5, "AllReduce Avg max_err=" + std::to_string(max_err_avg));
    CHECK(max_err_max == 0.0, "AllReduce Max exact mismatch");
  }
}

void test_reduce_scatter_and_allgather(int world_size) {
  const size_t shard_len = 517; // Odd non-power-of-2 shard size
  const size_t total = static_cast<size_t>(world_size) * shard_len;

  std::vector<std::vector<float>> inputs(static_cast<size_t>(world_size), std::vector<float>(total));
  std::vector<double> expected_total(total, 0.0);
  for (int r = 0; r < world_size; ++r) {
    for (size_t i = 0; i < total; ++i) {
      float v = static_cast<float>((r + 1) * 0.25 + static_cast<double>(i % 19) * 0.05);
      inputs[static_cast<size_t>(r)][i] = v;
      expected_total[i] += static_cast<double>(v);
    }
  }

  for (AllReduceAlgo algo : {AllReduceAlgo::Ring, AllReduceAlgo::Rabenseifner}) {
    std::vector<std::vector<float>> gathered(static_cast<size_t>(world_size), std::vector<float>(total));
    run_threaded_mesh(world_size, 16 * 1024, [&](Communicator& comm) {
      const size_t r = static_cast<size_t>(comm.rank());
      std::vector<float> my_shard(shard_len, 0.0f);
      comm.reduce_scatter(inputs[r].data(), my_shard.data(), shard_len, ReduceOp::Sum, algo);
      comm.all_gather(my_shard.data(), gathered[r].data(), shard_len * sizeof(float), algo);
    });

    double max_err = 0.0;
    for (int r = 0; r < world_size; ++r) {
      for (size_t i = 0; i < total; ++i) {
        max_err = std::max(
            max_err,
            std::abs(static_cast<double>(gathered[static_cast<size_t>(r)][i]) - expected_total[i]));
      }
    }
    CHECK(max_err < 1e-5, "ReduceScatter+AllGather error=" + std::to_string(max_err));
  }
}

void test_broadcast_and_all_to_all(int world_size) {
  const size_t bcast_len = 4096;
  std::vector<float> root_data(bcast_len);
  for (size_t i = 0; i < bcast_len; ++i) root_data[i] = static_cast<float>(i) * 0.125f - 100.0f;

  // Binomial tree broadcast from root = world_size - 1
  const int root = world_size - 1;
  std::vector<std::vector<float>> bcast_out(static_cast<size_t>(world_size), std::vector<float>(bcast_len, 0.0f));
  run_threaded_mesh(world_size, 16 * 1024, [&](Communicator& comm) {
    const size_t r = static_cast<size_t>(comm.rank());
    if (comm.rank() == root) bcast_out[r] = root_data;
    comm.broadcast(bcast_out[r].data(), bcast_len * sizeof(float), root);
  });
  for (int r = 0; r < world_size; ++r) {
    CHECK(bcast_out[static_cast<size_t>(r)] == root_data, "Binomial broadcast mismatch");
  }

  // Uniform MoE All-to-All
  const size_t per_peer_elems = 300;
  std::vector<std::vector<int32_t>> a2a_out(
      static_cast<size_t>(world_size),
      std::vector<int32_t>(static_cast<size_t>(world_size) * per_peer_elems, -1));
  run_threaded_mesh(world_size, 8 * 1024, [&](Communicator& comm) {
    const int r = comm.rank();
    std::vector<int32_t> send_buf(static_cast<size_t>(world_size) * per_peer_elems);
    for (int dst = 0; dst < world_size; ++dst) {
      for (size_t k = 0; k < per_peer_elems; ++k) {
        send_buf[static_cast<size_t>(dst) * per_peer_elems + k] =
            r * 100000 + dst * 1000 + static_cast<int32_t>(k);
      }
    }
    comm.all_to_all(send_buf.data(), a2a_out[static_cast<size_t>(r)].data(), per_peer_elems * sizeof(int32_t));
  });
  for (int r = 0; r < world_size; ++r) {
    for (int src = 0; src < world_size; ++src) {
      for (size_t k = 0; k < per_peer_elems; ++k) {
        int32_t expected = src * 100000 + r * 1000 + static_cast<int32_t>(k);
        int32_t got = a2a_out[static_cast<size_t>(r)][static_cast<size_t>(src) * per_peer_elems + k];
        if (got != expected) {
          CHECK(false, "All-to-All value mismatch");
          return;
        }
      }
    }
  }

  // Imbalanced MoE All-to-All-v (Zipfian / skewed expert token counts including 0)
  std::vector<std::vector<size_t>> matrix(
      static_cast<size_t>(world_size), std::vector<size_t>(static_cast<size_t>(world_size), 0));
  for (int s = 0; s < world_size; ++s) {
    for (int d = 0; d < world_size; ++d) {
      // Expert 0 gets hot load, some pairs send 0 elements
      matrix[static_cast<size_t>(s)][static_cast<size_t>(d)] =
          (d == 0) ? static_cast<size_t>(64 + 16 * s)
                   : (((s + d) % 3 == 0) ? 0 : static_cast<size_t>(12 + d * 4));
    }
  }

  run_threaded_mesh(world_size, 8 * 1024, [&](Communicator& comm) {
    const int r = comm.rank();
    std::vector<size_t> sc(static_cast<size_t>(world_size)), sd(static_cast<size_t>(world_size));
    std::vector<size_t> rc(static_cast<size_t>(world_size)), rd(static_cast<size_t>(world_size));
    size_t s_tot = 0, r_tot = 0;
    for (int p = 0; p < world_size; ++p) {
      sc[static_cast<size_t>(p)] = matrix[static_cast<size_t>(r)][static_cast<size_t>(p)] * sizeof(int32_t);
      sd[static_cast<size_t>(p)] = s_tot;
      s_tot += sc[static_cast<size_t>(p)];

      rc[static_cast<size_t>(p)] = matrix[static_cast<size_t>(p)][static_cast<size_t>(r)] * sizeof(int32_t);
      rd[static_cast<size_t>(p)] = r_tot;
      r_tot += rc[static_cast<size_t>(p)];
    }
    std::vector<int32_t> sbuf(s_tot / sizeof(int32_t));
    std::vector<int32_t> rbuf(r_tot / sizeof(int32_t), -1);
    for (int d = 0; d < world_size; ++d) {
      const size_t cnt = matrix[static_cast<size_t>(r)][static_cast<size_t>(d)];
      const size_t off = sd[static_cast<size_t>(d)] / sizeof(int32_t);
      for (size_t k = 0; k < cnt; ++k) sbuf[off + k] = r * 10000 + d * 100 + static_cast<int32_t>(k);
    }
    comm.all_to_all_v(sbuf.data(), sc.data(), sd.data(), rbuf.data(), rc.data(), rd.data());
    for (int s = 0; s < world_size; ++s) {
      const size_t cnt = matrix[static_cast<size_t>(s)][static_cast<size_t>(r)];
      const size_t off = rd[static_cast<size_t>(s)] / sizeof(int32_t);
      for (size_t k = 0; k < cnt; ++k) {
        int32_t expected = s * 10000 + r * 100 + static_cast<int32_t>(k);
        CHECK(rbuf[off + k] == expected, "All-to-All-v mismatch");
      }
    }
  });
}

void test_communicator_split_2d() {
  // 4 ranks split into 2 TP groups ({0,1}, {2,3}) and 2 DP groups ({0,2}, {1,3})
  std::vector<float> tp_res(4, 0.0f);
  std::vector<float> dp_res(4, 0.0f);
  run_threaded_mesh(4, 16 * 1024, [&](Communicator& world) {
    const int r = world.rank();
    auto tp = world.split(r / 2, r);
    auto dp = world.split(r % 2, r);

    float v_tp = static_cast<float>(r + 1); // group 0: 1+2=3, group 1: 3+4=7
    tp->all_reduce(&v_tp, 1, ReduceOp::Sum, AllReduceAlgo::Rabenseifner);
    tp_res[static_cast<size_t>(r)] = v_tp;

    float v_dp = static_cast<float>(r + 1); // group 0: 1+3=4, group 1: 2+4=6
    dp->all_reduce(&v_dp, 1, ReduceOp::Sum, AllReduceAlgo::Ring);
    dp_res[static_cast<size_t>(r)] = v_dp;
  });
  CHECK(std::abs(tp_res[0] - 3.0f) < 1e-6f && std::abs(tp_res[1] - 3.0f) < 1e-6f, "TP group 0");
  CHECK(std::abs(tp_res[2] - 7.0f) < 1e-6f && std::abs(tp_res[3] - 7.0f) < 1e-6f, "TP group 1");
  CHECK(std::abs(dp_res[0] - 4.0f) < 1e-6f && std::abs(dp_res[2] - 4.0f) < 1e-6f, "DP group 0");
  CHECK(std::abs(dp_res[1] - 6.0f) < 1e-6f && std::abs(dp_res[3] - 6.0f) < 1e-6f, "DP group 1");
}

void test_multiprocess_posix_shm_and_c_abi() {
  // Fork 4 real OS processes communicating via POSIX SHM + C ABI + sub-comm split,
  // streaming a payload (2 MiB) larger than the SPSC ring slot (64 KiB).
  const int world = 4;
  const std::string rdv = "test_mp_shm_" + std::to_string(getpid());
  const std::string shm_name = Communicator::make_shm_name(rdv);

  std::vector<pid_t> pids;
  for (int r = 0; r < world; ++r) {
    pid_t pid = ::fork();
    if (pid == 0) {
      meshgrad_comm_t* comm = meshgrad_comm_create_shm(r, world, rdv.c_str(), 64 * 1024);
      if (!comm) _exit(10);

      const size_t n = 512 * 1024; // 2 MiB of float32 (> 2 * 64 KiB SPSC ring)
      std::vector<float> buf(n, static_cast<float>(r + 1));
      if (meshgrad_all_reduce_f32(comm, buf.data(), n, MESHGRAD_OP_SUM, MESHGRAD_ALGO_RING) != 0) {
        _exit(11);
      }
      // Expected sum = 1 + 2 + 3 + 4 = 10.0f
      for (size_t i = 0; i < n; i += 1021) {
        if (std::abs(buf[i] - 10.0f) > 1e-5f) _exit(12);
      }

      // Verify Rabenseifner on same communicator
      std::fill(buf.begin(), buf.end(), static_cast<float>(2 * r + 1));
      if (meshgrad_all_reduce_f32(
              comm, buf.data(), n, MESHGRAD_OP_AVG, MESHGRAD_ALGO_RABENSEIFNER) != 0) {
        _exit(13);
      }
      // Expected avg = (1 + 3 + 5 + 7) / 4 = 4.0f
      for (size_t i = 0; i < n; i += 1021) {
        if (std::abs(buf[i] - 4.0f) > 1e-5f) _exit(14);
      }

      // Verify C-ABI sub-communicator split
      meshgrad_comm_t* sub = meshgrad_comm_split(comm, r / 2, r);
      if (!sub) _exit(15);
      float x = static_cast<float>(r + 1);
      if (meshgrad_all_reduce_f32(sub, &x, 1, MESHGRAD_OP_SUM, MESHGRAD_ALGO_RING) != 0) _exit(16);
      float expected = (r < 2) ? 3.0f : 7.0f;
      if (std::abs(x - expected) > 1e-5f) _exit(17);

      meshgrad_comm_destroy(sub);
      meshgrad_comm_destroy(comm);
      _exit(0);
    }
    pids.push_back(pid);
  }

  for (int r = 0; r < world; ++r) {
    int status = 0;
    ::waitpid(pids[static_cast<size_t>(r)], &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "Child rank " + std::to_string(r) + " exited with code " +
              std::to_string(WEXITSTATUS(status)));
  }

  // Verify clean SHM teardown (segment must already be unlinked!)
  int probe = ::shm_open(shm_name.c_str(), O_RDONLY, 0600);
  CHECK(probe < 0, "POSIX SHM segment leaked after teardown: " + shm_name);
  if (probe >= 0) {
    ::close(probe);
    ::shm_unlink(shm_name.c_str());
  }
}

void test_tcp_transport() {
  const int world = 4;
  const uint16_t base_port = static_cast<uint16_t>(31000 + (getpid() % 5000));
  const size_t n = 16384; // 64 KiB
  std::vector<std::vector<float>> outputs(static_cast<size_t>(world));
  std::vector<std::thread> threads;
  std::vector<std::exception_ptr> errs(static_cast<size_t>(world));

  for (int r = 0; r < world; ++r) {
    threads.emplace_back([&, r]() {
      try {
        auto comm = Communicator::create_tcp(r, world, "127.0.0.1", base_port);
        std::vector<float> buf(n, static_cast<float>(r + 1));
        comm->all_reduce(buf.data(), n, ReduceOp::Sum, AllReduceAlgo::Rabenseifner);
        comm->barrier();
        outputs[static_cast<size_t>(r)] = std::move(buf);
      } catch (...) {
        errs[static_cast<size_t>(r)] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int r = 0; r < world; ++r) {
    if (errs[static_cast<size_t>(r)]) std::rethrow_exception(errs[static_cast<size_t>(r)]);
    CHECK(std::abs(outputs[static_cast<size_t>(r)][0] - 10.0f) < 1e-5f, "TCP Rabenseifner sum");
    CHECK(std::abs(outputs[static_cast<size_t>(r)][n - 1] - 10.0f) < 1e-5f, "TCP Rabenseifner tail");
  }
}

void test_alpha_beta_model() {
  AlphaBetaModel m;
  m.alpha_us = 2.0;
  m.bw_gbps = 20.0; // 20,000 bytes/us

  // For small messages at N=8: Rabenseifner (6*alpha) must predict lower latency than Ring (14*alpha)
  const double ring_small = m.predict_ring_allreduce_us(8, 4096);
  const double rhd_small = m.predict_rabenseifner_allreduce_us(8, 4096);
  const double tree_small = m.predict_tree_allreduce_us(8, 4096);
  CHECK(rhd_small < ring_small, "Small payload: Rabenseifner < Ring");
  CHECK(tree_small < ring_small, "Small payload: Tree < Ring");

  // For large messages (64 MiB) at N=8: Ring & Rabenseifner (1.75 M/B) crush Tree (6 M/B)
  const size_t big = 64ULL * 1024 * 1024;
  const double ring_big = m.predict_ring_allreduce_us(8, big);
  const double rhd_big = m.predict_rabenseifner_allreduce_us(8, big);
  const double tree_big = m.predict_tree_allreduce_us(8, big);
  CHECK(ring_big < tree_big * 0.35, "Large payload: Ring << Tree (bandwidth optimal)");
  CHECK(rhd_big < tree_big * 0.35, "Large payload: Rabenseifner << Tree");

  // Round-trip parameter fit from synthetic Ring timings
  auto fitted = AlphaBetaModel::fit_from_ring(8, 4096, ring_small, big, ring_big);
  CHECK(std::abs(fitted.alpha_us - m.alpha_us) < 1e-3, "AlphaBeta fit alpha accuracy");
  CHECK(std::abs(fitted.bw_gbps - m.bw_gbps) < 1e-2, "AlphaBeta fit bw accuracy");
}

void test_adversarial_regressions() {
  // 1. In-place all_to_all (send_buf == recv_buf) must not corrupt unread peer slices!
  const int world = 4;
  const size_t per_peer = 64;
  std::vector<std::vector<int32_t>> inplace_out(static_cast<size_t>(world));
  run_threaded_mesh(world, 4 * 1024, [&](Communicator& comm) {
    const int r = comm.rank();
    std::vector<int32_t> buf(static_cast<size_t>(world) * per_peer);
    for (int dst = 0; dst < world; ++dst) {
      for (size_t k = 0; k < per_peer; ++k) {
        buf[static_cast<size_t>(dst) * per_peer + k] = r * 10000 + dst * 100 + static_cast<int32_t>(k);
      }
    }
    comm.all_to_all(buf.data(), buf.data(), per_peer * sizeof(int32_t));
    inplace_out[static_cast<size_t>(r)] = std::move(buf);
  });
  for (int r = 0; r < world; ++r) {
    for (int src = 0; src < world; ++src) {
      for (size_t k = 0; k < per_peer; ++k) {
        int32_t expected = src * 10000 + r * 100 + static_cast<int32_t>(k);
        CHECK(inplace_out[static_cast<size_t>(r)][static_cast<size_t>(src) * per_peer + k] == expected,
              "In-place all_to_all aliasing mismatch");
      }
    }
  }

  // 2. Communicator::split() after reset_stats() must generate distinct sub-communicators
  run_threaded_mesh(4, 8 * 1024, [&](Communicator& world_comm) {
    const int r = world_comm.rank();
    auto sub1 = world_comm.split(r / 2, r);
    world_comm.reset_stats();
    auto sub2 = world_comm.split(r / 2, r);
    CHECK(sub1->rendezvous_id() != sub2->rendezvous_id(),
          "split() after reset_stats() must not collide sub_id");
    float a = static_cast<float>(r + 1);
    float b = static_cast<float>(r + 10);
    sub1->all_reduce(&a, 1, ReduceOp::Sum, AllReduceAlgo::Ring);
    sub2->all_reduce(&b, 1, ReduceOp::Sum, AllReduceAlgo::Ring);
    CHECK(std::abs(a - (r < 2 ? 3.0f : 7.0f)) < 1e-6f, "sub1 after reset_stats");
    CHECK(std::abs(b - (r < 2 ? 21.0f : 25.0f)) < 1e-6f, "sub2 after reset_stats");
  });

  // 3. Self-send / self-recv rejection & layout overflow protection
  bool threw_overflow = false;
  try {
    (void)Communicator::create_in_process_mesh(4, std::numeric_limits<size_t>::max() - 16);
  } catch (const std::overflow_error&) {
    threw_overflow = true;
  }
  CHECK(threw_overflow, "Huge slot_bytes must throw std::overflow_error");

  auto comms = Communicator::create_in_process_mesh(2, 4096);
  bool threw_self_send = false;
  try {
    int x = 1;
    comms[0]->send(&x, sizeof(x), 0, 1);
  } catch (const std::invalid_argument&) {
    threw_self_send = true;
  }
  CHECK(threw_self_send, "Blocking self-send must throw invalid_argument");

  // 4. TCP sub-communicator split (verifies ephemeral port bucketing & no collisions)
  const uint16_t base_port = static_cast<uint16_t>(36500 + (getpid() % 4000));
  std::vector<float> tcp_sub_res(4, 0.0f);
  std::vector<std::thread> threads;
  std::vector<std::exception_ptr> errs(4);
  for (int r = 0; r < 4; ++r) {
    threads.emplace_back([&, r]() {
      try {
        auto comm = Communicator::create_tcp(r, 4, "127.0.0.1", base_port);
        auto sub = comm->split(r % 2, r);
        float v = static_cast<float>(r + 1);
        sub->all_reduce(&v, 1, ReduceOp::Sum, AllReduceAlgo::Ring);
        tcp_sub_res[static_cast<size_t>(r)] = v;
      } catch (...) {
        errs[static_cast<size_t>(r)] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int r = 0; r < 4; ++r) {
    if (errs[static_cast<size_t>(r)]) std::rethrow_exception(errs[static_cast<size_t>(r)]);
  }
  CHECK(std::abs(tcp_sub_res[0] - 4.0f) < 1e-6f && std::abs(tcp_sub_res[2] - 4.0f) < 1e-6f,
        "TCP split group 0");
  CHECK(std::abs(tcp_sub_res[1] - 6.0f) < 1e-6f && std::abs(tcp_sub_res[3] - 6.0f) < 1e-6f,
        "TCP split group 1");
}

} // namespace

int main() {
  std::cout << "=== Running meshgrad miniccl unit test suite ===\n";

  // Run multi-process fork() POSIX SHM test first while parent is strictly single-threaded
  // (safe under ASan, UBSan, and TSan!).
  test_multiprocess_posix_shm_and_c_abi();
  std::cout << "[PASS] Multi-process POSIX SHM + C ABI + clean unlink\n";

  // AllReduce equivalence across 2, 3 (non-pow2), 4, and 8 ranks and edge-case counts
  for (int n : {2, 3, 4, 8}) {
    test_allreduce_equivalence(n, 3);       // count < N
    test_allreduce_equivalence(n, 13);      // small non-divisible
    test_allreduce_equivalence(n, 4097);    // medium non-divisible
    test_allreduce_equivalence(n, 32768);   // > slot_bytes streaming test (128 KiB > 32 KiB slot)
  }
  std::cout << "[PASS] AllReduce (Ring vs Rabenseifner vs Tree vs Serial) across 2/3/4/8 ranks\n";

  for (int n : {2, 4, 8}) {
    test_reduce_scatter_and_allgather(n);
    test_broadcast_and_all_to_all(n);
  }
  std::cout << "[PASS] ReduceScatter, AllGather, Binomial Broadcast, MoE All-to-All & All-to-All-v\n";

  test_communicator_split_2d();
  std::cout << "[PASS] 2D sub-communicator split (TP x DP)\n";

  test_tcp_transport();
  std::cout << "[PASS] Full-duplex POSIX TCP transport (4 ranks)\n";

  test_alpha_beta_model();
  std::cout << "[PASS] Analytical alpha-beta model invariants\n";

  test_adversarial_regressions();
  std::cout << "[PASS] Adversarial regressions (in-place All-to-All, split after reset_stats, overflow, self-send, TCP split)\n";

  if (g_failures > 0) {
    std::cerr << "FAILED with " << g_failures << " assertion failure(s).\n";
    return 1;
  }
  std::cout << "ALL miniccl tests PASSED!\n";
  return 0;
}

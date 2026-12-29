#include "meshgrad/async_checkpointer.hpp"
#include "meshgrad/miniccl_c.h"

#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace meshgrad;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n"; \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

std::filesystem::path make_temp_dir(const std::string& tag) {
  auto p = std::filesystem::temp_directory_path() /
           ("meshgrad_ckpt_" + tag + "_" + std::to_string(getpid()));
  std::filesystem::remove_all(p);
  std::filesystem::create_directories(p);
  return p;
}

void test_crypto_vectors() {
  // IEEE 802.3 CRC32 standard test vector: "123456789" -> 0xCBF43926
  const char* s = "123456789";
  CHECK(crc32_ieee(s, 9) == 0xCBF43926U, "IEEE CRC32 standard vector");

  // FIPS 180-4 SHA-256 standard vectors: "" and "abc"
  CHECK(
      sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "SHA-256 empty vector");
  CHECK(
      sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      "SHA-256 'abc' vector");
}

void test_roundtrip_and_sdc_tamper_detection() {
  auto dir = make_temp_dir("sdc");
  TraceLogger trace;
  {
    AsyncCheckpointer ckpt(dir, true, &trace);

    std::vector<float> w_attn(4096);
    std::vector<float> w_mlp(8192);
    for (size_t i = 0; i < w_attn.size(); ++i) w_attn[i] = static_cast<float>(i) * 0.01f - 12.0f;
    for (size_t i = 0; i < w_mlp.size(); ++i) w_mlp[i] = std::sin(static_cast<float>(i) * 0.1f);

    std::vector<TensorView> tensors = {
        {"layer0.attn.weight", "float32", {64, 64}, w_attn.data(), w_attn.size() * sizeof(float)},
        {"layer0.mlp.weight", "float32", {128, 64}, w_mlp.data(), w_mlp.size() * sizeof(float)},
    };

    ckpt.save_async(10, 0, tensors);
    ckpt.wait_all();

    auto loaded = AsyncCheckpointer::load_and_verify(dir, 10, 0, true);
    CHECK(loaded.ok, "Verified round-trip load failed: " + loaded.error_message);
    CHECK(loaded.tensors.size() == 2, "Loaded tensor count");
    CHECK(
        std::memcmp(loaded.tensors[0].bytes.data(), w_attn.data(), w_attn.size() * sizeof(float)) ==
            0,
        "Exact bit-for-bit w_attn restore");
    CHECK(
        std::memcmp(loaded.tensors[1].bytes.data(), w_mlp.data(), w_mlp.size() * sizeof(float)) ==
            0,
        "Exact bit-for-bit w_mlp restore");

    // Inject a 1-bit Silent Data Corruption (SDC) flip near the end of layer0.mlp.weight!
    auto shard_path = AsyncCheckpointer::shard_file_path(dir, 10, 0);
    {
      std::fstream f(shard_path, std::ios::in | std::ios::out | std::ios::binary);
      CHECK(f.good(), "Open shard for SDC bit-flip injection");
      f.seekg(-17, std::ios::end);
      char byte = 0;
      f.read(&byte, 1);
      byte ^= 0x04; // Single bit flip!
      f.seekp(-17, std::ios::end);
      f.write(&byte, 1);
      f.flush();
    }

    auto corrupted = AsyncCheckpointer::load_and_verify(dir, 10, 0, true);
    CHECK(!corrupted.ok, "1-bit SDC flip MUST be rejected");
    CHECK(
        corrupted.corrupted_tensor == "layer0.mlp.weight",
        "Must pinpoint exact corrupted tensor (got: " + corrupted.corrupted_tensor + ")");
  }
  std::filesystem::remove_all(dir);
}

void test_crash_safe_atomic_commit() {
  auto dir = make_temp_dir("atomic");
  {
    AsyncCheckpointer ckpt(dir, false);
    std::vector<float> w(1024, 3.14159f);
    std::vector<TensorView> tensors = {
        {"embed.weight", "float32", {32, 32}, w.data(), w.size() * sizeof(float)},
    };
    ckpt.save_async(4, 0, tensors);
    ckpt.wait_all();

    // Simulate a crash mid-write during step 5 leaving behind an uncommitted .tmp dir
    auto fake_tmp = dir / "step_00000005_r0.tmp";
    std::filesystem::create_directories(fake_tmp);
    std::ofstream partial(fake_tmp / "rank_0.mgckpt", std::ios::binary);
    partial << "PARTIAL_CRASH_BYTES";
    partial.close();

    uint64_t latest = 0;
    CHECK(AsyncCheckpointer::find_latest_committed_step(dir, latest), "Find latest committed step");
    CHECK(latest == 4, "Must ignore partial step_5.tmp and select committed step 4");

    auto res = AsyncCheckpointer::load_and_verify(dir, latest, 0, true);
    CHECK(res.ok, "Committed step 4 remains intact after simulated step 5 crash");
  }
  std::filesystem::remove_all(dir);
}

void test_double_buffered_async_stall_reduction_and_trace() {
  auto dir = make_temp_dir("stall");
  TraceLogger trace;
  const size_t num_floats = 4 * 1024 * 1024; // 16 MiB checkpoint payload
  std::vector<float> param(num_floats, 1.25f);
  std::vector<TensorView> views = {
      {"transformer.weights", "float32", {4096, 1024}, param.data(), num_floats * sizeof(float)},
  };

  {
    AsyncCheckpointer ckpt(dir, true, &trace);

    // Measure synchronous baseline (inline hash + disk write + fsync)
    auto sync_st = ckpt.save_sync(1, 0, views);

    // Measure double-buffered async (foreground stall = host-RAM memcpy only!)
    // Enqueue 2 steps back-to-back to exercise both double-buffer slots under TSan!
    auto async_st1 = ckpt.save_async(2, 0, views);
    param[0] = 2.5f; // Mutate live training weights immediately after save_async returns!
    auto async_st2 = ckpt.save_async(3, 0, views);
    ckpt.wait_all();

    std::cout << "  [16 MiB fsync=true] sync_stall=" << sync_st.stall_ms
              << " ms vs async_stall=" << async_st1.stall_ms
              << " ms (speedup=" << (sync_st.stall_ms / std::max(0.01, async_st1.stall_ms))
              << "x)\n";

    // Async stall (pure host memcpy) must be strictly lower than sync (hash + write + fsync)
    CHECK(async_st1.stall_ms < sync_st.stall_ms, "Async stall must be smaller than sync stall");

    // Verify step 2 captured the OLD value (1.25f) despite immediate live weight mutation!
    auto r2 = AsyncCheckpointer::load_and_verify(dir, 2, 0, true);
    auto r3 = AsyncCheckpointer::load_and_verify(dir, 3, 0, true);
    CHECK(r2.ok && r3.ok, "Both double-buffered async steps verified");
    float v2 = 0.0f, v3 = 0.0f;
    std::memcpy(&v2, r2.tensors[0].bytes.data(), sizeof(float));
    std::memcpy(&v3, r3.tensors[0].bytes.data(), sizeof(float));
    CHECK(std::abs(v2 - 1.25f) < 1e-6f, "Step 2 snapshot isolated from post-enqueue mutation");
    CHECK(std::abs(v3 - 2.5f) < 1e-6f, "Step 3 snapshot captured updated weight");

    auto trace_path = (dir / "ckpt_trace.json").string();
    trace.write_json(trace_path);
    CHECK(std::filesystem::file_size(trace_path) > 100, "Perfetto JSON trace written");
  }
  std::filesystem::remove_all(dir);
}

void test_c_abi_checkpointer() {
  auto dir = make_temp_dir("cabi");
  meshgrad_ckpt_t* ckpt = meshgrad_ckpt_create(dir.c_str(), 0);
  CHECK(ckpt != nullptr, "C ABI ckpt create");

  std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
  const char* names[1] = {"w"};
  const void* ptrs[1] = {a.data()};
  const size_t bytes[1] = {a.size() * sizeof(float)};
  double stall_ms = -1.0;

  CHECK(meshgrad_ckpt_save_async(ckpt, 7, 0, 1, names, ptrs, bytes, &stall_ms) == 0,
        "C ABI save_async");
  CHECK(stall_ms >= 0.0, "C ABI stall_ms populated");
  CHECK(meshgrad_ckpt_wait_all(ckpt) == 0, "C ABI wait_all");

  uint64_t latest = 0;
  CHECK(meshgrad_ckpt_find_latest(dir.c_str(), &latest) == 1 && latest == 7, "C ABI find_latest");

  std::vector<float> restored(4, 0.0f);
  void* dsts[1] = {restored.data()};
  CHECK(meshgrad_ckpt_load_verify(dir.c_str(), 7, 0, 1, names, dsts, bytes) == 0,
        "C ABI load_verify");
  CHECK(restored == a, "C ABI restored values match");

  meshgrad_ckpt_destroy(ckpt);
  std::filesystem::remove_all(dir);
}

void test_ettr_model_and_tracker() {
  // 1024-GPU cluster, 1000h per-GPU MTBF (~0.98h cluster MTBF), 120s restart overhead:
  // Sync checkpoint stalls 25s -> Young-Daly interval is large -> high lost work on failure.
  // Async checkpoint stalls 0.25s -> Young-Daly interval is 10x shorter -> significantly higher ETTR!
  const double tc_sync = EttrModel::young_daly_interval_sec(1024, 1000.0, 25.0);
  const double tc_async = EttrModel::young_daly_interval_sec(1024, 1000.0, 0.25);
  CHECK(tc_async < tc_sync * 0.2, "Async enables much tighter Young-Daly checkpoint cadence");

  const double ettr_sync = EttrModel::compute_ettr(1024, 1000.0, tc_sync, 25.0, 120.0);
  const double ettr_async = EttrModel::compute_ettr(1024, 1000.0, tc_async, 0.25, 120.0);
  CHECK(ettr_async > ettr_sync + 0.05, "Async checkpointing improves 1024-GPU ETTR");

  EttrTracker tracker;
  for (int i = 0; i < 100; ++i) tracker.record_productive_step_ms(50.0);
  tracker.record_ckpt_stall_ms(10.0);
  tracker.record_failure_recovery_ms(200.0, 300.0);
  const double expected = 5000.0 / 5510.0;
  CHECK(std::abs(tracker.ettr() - expected) < 1e-6, "Empirical EttrTracker math");
}

void test_adversarial_checkpointer_and_trace_regressions() {
  // 1. TraceLogger concurrent now_us() + clear() (TSan race regression) + control-char escaping
  {
    TraceLogger trace;
    std::atomic<bool> stop{false};
    std::thread reader([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        volatile double t = trace.now_us();
        (void)t;
      }
    });
    for (int i = 0; i < 200; ++i) {
      trace.clear();
      trace.add_complete("ev\n\t\"\\", "cat\r", 0, 1, 1.0, 2.0);
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();

    auto dir = make_temp_dir("trace_esc");
    auto p = dir / "trace.json";
    trace.write_json(p.string());
    std::ifstream in(p);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(content.find("\\n\\t\\\"\\\\") != std::string::npos, "TraceLogger JSON control escaping");
    std::filesystem::remove_all(dir);
  }

  // 2. save_async null-data validation + zero-byte empty tensor + rank/step spoofing + multi-rank completeness
  auto dir = make_temp_dir("adv_ckpt");
  {
    AsyncCheckpointer ckpt(dir, false);

    // Null data with non-zero bytes must throw without wedging the slot
    bool threw_null = false;
    try {
      std::vector<TensorView> bad = {{"bad", "float32", {4}, nullptr, 16}};
      (void)ckpt.save_async(1, 0, bad);
    } catch (const std::invalid_argument&) {
      threw_null = true;
    }
    CHECK(threw_null, "save_async rejects null pointer with non-zero bytes");

    // Empty tensor (num_bytes=0, data=nullptr) must round-trip cleanly without UBSan issues
    std::vector<TensorView> empty_views = {{"empty_tensor", "float32", {0}, nullptr, 0}};
    ckpt.save_async(2, 0, empty_views);
    ckpt.wait_all();
    auto empty_loaded = AsyncCheckpointer::load_and_verify(dir, 2, 0, true);
    CHECK(empty_loaded.ok && empty_loaded.tensors.size() == 1 && empty_loaded.tensors[0].bytes.empty(),
          "Empty tensor checkpoint round-trip");

    // Rank/step spoofing: copying rank_0.mgckpt to rank_1.mgckpt MUST be rejected!
    std::vector<float> w = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<TensorView> valid = {{"w", "float32", {4}, w.data(), w.size() * sizeof(float)}};
    ckpt.save_async(4, 0, valid);
    ckpt.save_async(4, 1, valid);
    ckpt.wait_all();

    auto r0_path = AsyncCheckpointer::shard_file_path(dir, 4, 0);
    auto r1_path = AsyncCheckpointer::shard_file_path(dir, 4, 1);
    std::filesystem::copy_file(r0_path, r1_path, std::filesystem::copy_options::overwrite_existing);
    auto spoofed = AsyncCheckpointer::load_and_verify(dir, 4, 1, true);
    CHECK(!spoofed.ok, "Swapped rank_0 -> rank_1 shard MUST be rejected by header identity check");

    // Trailing garbage bytes appended to a valid shard MUST be rejected
    {
      std::ofstream app(r0_path, std::ios::binary | std::ios::app);
      app << "EXTRA";
    }
    auto trailing = AsyncCheckpointer::load_and_verify(dir, 4, 0, true);
    CHECK(!trailing.ok, "Shard with trailing garbage bytes MUST be rejected");

    // Multi-rank completeness: step 10 commits rank 0 & 1; step 11 commits only rank 0 ->
    // find_latest_committed_step(expected_world_size=2) must select step 10, not partial step 11!
    ckpt.save_async(10, 0, valid);
    ckpt.save_async(10, 1, valid);
    ckpt.save_async(11, 0, valid);
    ckpt.wait_all();

    uint64_t latest_2rank = 0;
    CHECK(AsyncCheckpointer::find_latest_committed_step(dir, latest_2rank, 2),
          "Multi-rank latest step discovery");
    CHECK(latest_2rank == 10,
          "Multi-rank find_latest must skip incomplete step 11 (got " +
              std::to_string(latest_2rank) + ")");
  }
  std::filesystem::remove_all(dir);
}

} // namespace

int main() {
  std::cout << "=== Running meshgrad AsyncCheckpointer + SDC + ETTR test suite ===\n";

  test_crypto_vectors();
  std::cout << "[PASS] IEEE CRC32 & FIPS 180-4 SHA-256 NIST vectors\n";

  test_roundtrip_and_sdc_tamper_detection();
  std::cout << "[PASS] Round-trip verification + 1-bit SDC bit-flip tamper detection\n";

  test_crash_safe_atomic_commit();
  std::cout << "[PASS] Crash-safe atomic directory commit (ignores partial .tmp)\n";

  test_double_buffered_async_stall_reduction_and_trace();
  std::cout << "[PASS] Double-buffered async stall reduction + mutation isolation + Perfetto trace\n";

  test_c_abi_checkpointer();
  std::cout << "[PASS] C ABI checkpointer bridge\n";

  test_ettr_model_and_tracker();
  std::cout << "[PASS] Analytical Young-Daly ETTR model & empirical EttrTracker\n";

  test_adversarial_checkpointer_and_trace_regressions();
  std::cout << "[PASS] Adversarial regressions (TraceLogger TSan/JSON, null-data, empty tensor, rank spoof, trailing bytes, multi-rank completeness)\n";

  if (g_failures > 0) {
    std::cerr << "FAILED with " << g_failures << " assertion failure(s).\n";
    return 1;
  }
  std::cout << "ALL checkpointer tests PASSED!\n";
  return 0;
}

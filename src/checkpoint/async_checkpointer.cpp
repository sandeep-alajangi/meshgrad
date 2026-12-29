#include "meshgrad/async_checkpointer.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace meshgrad {

namespace {

// ---------------------------------------------------------------------------
// IEEE 802.3 CRC32 (polynomial 0xEDB88320, standard 256-entry lookup table)
// ---------------------------------------------------------------------------
const std::array<uint32_t, 256>& crc32_table() noexcept {
  static const std::array<uint32_t, 256> table = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  return table;
}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (clean-room pure C++20 implementation, zero external deps)
// ---------------------------------------------------------------------------
constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32U - n));
}

struct Sha256Ctx {
  uint32_t h[8] = {
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  uint64_t total_len = 0;
  uint8_t block[64]{};
  size_t block_len = 0;

  void compress(const uint8_t blk[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) |
             (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
             static_cast<uint32_t>(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = hh + S1 + ch + kSha256K[static_cast<size_t>(i)] + w[i];
      const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;

      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void update(const uint8_t* data, size_t len) noexcept {
    if (len == 0 || data == nullptr) return;
    total_len += len;
    size_t i = 0;
    if (block_len > 0) {
      const size_t take = std::min(len, 64 - block_len);
      std::memcpy(block + block_len, data, take);
      block_len += take;
      i += take;
      if (block_len == 64) {
        compress(block);
        block_len = 0;
      }
    }
    while (i + 64 <= len) {
      compress(data + i);
      i += 64;
    }
    if (i < len) {
      block_len = len - i;
      std::memcpy(block, data + i, block_len);
    }
  }

  std::array<uint8_t, 32> finish() noexcept {
    const uint64_t total_bits = total_len * 8ULL;
    block[block_len++] = 0x80U;
    if (block_len > 56) {
      std::memset(block + block_len, 0, 64 - block_len);
      compress(block);
      block_len = 0;
    }
    std::memset(block + block_len, 0, 56 - block_len);
    for (int i = 0; i < 8; ++i) {
      block[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFU);
    }
    compress(block);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
      out[static_cast<size_t>(4 * i + 0)] = static_cast<uint8_t>((h[i] >> 24) & 0xFFU);
      out[static_cast<size_t>(4 * i + 1)] = static_cast<uint8_t>((h[i] >> 16) & 0xFFU);
      out[static_cast<size_t>(4 * i + 2)] = static_cast<uint8_t>((h[i] >> 8) & 0xFFU);
      out[static_cast<size_t>(4 * i + 3)] = static_cast<uint8_t>(h[i] & 0xFFU);
    }
    return out;
  }
};

std::string bytes_to_hex(const std::array<uint8_t, 32>& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (size_t i = 0; i < 32; ++i) {
    out[2 * i] = kHex[digest[i] >> 4];
    out[2 * i + 1] = kHex[digest[i] & 0x0FU];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Binary Shard Wire Format (MGCKPT01)
// ---------------------------------------------------------------------------
constexpr char kShardMagic[8] = {'M', 'G', 'C', 'K', 'P', 'T', '0', '1'};

struct ShardFileHeader {
  char magic[8];
  uint32_t version;
  uint32_t rank;
  uint64_t step;
  uint64_t num_tensors;
  uint64_t meta_bytes;
  uint64_t payload_bytes;
  uint32_t payload_crc32;
  uint32_t header_crc32;
  uint8_t payload_sha256[32];
};

void write_all_fd(int fd, const void* buf, size_t len) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::write(fd, p + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("AsyncCheckpointer: write() failed");
    }
    off += static_cast<size_t>(n);
  }
}

void write_u32(std::vector<uint8_t>& out, uint32_t v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  out.insert(out.end(), p, p + sizeof(v));
}

void write_u64(std::vector<uint8_t>& out, uint64_t v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  out.insert(out.end(), p, p + sizeof(v));
}

void write_i64(std::vector<uint8_t>& out, int64_t v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  out.insert(out.end(), p, p + sizeof(v));
}

void write_str(std::vector<uint8_t>& out, const std::string& s) {
  write_u32(out, static_cast<uint32_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}

bool read_u32(const uint8_t* data, size_t len, size_t& off, uint32_t& v) {
  if (off > len || sizeof(v) > len - off) return false;
  std::memcpy(&v, data + off, sizeof(v));
  off += sizeof(v);
  return true;
}

bool read_u64(const uint8_t* data, size_t len, size_t& off, uint64_t& v) {
  if (off > len || sizeof(v) > len - off) return false;
  std::memcpy(&v, data + off, sizeof(v));
  off += sizeof(v);
  return true;
}

bool read_i64(const uint8_t* data, size_t len, size_t& off, int64_t& v) {
  if (off > len || sizeof(v) > len - off) return false;
  std::memcpy(&v, data + off, sizeof(v));
  off += sizeof(v);
  return true;
}

bool read_str(const uint8_t* data, size_t len, size_t& off, std::string& s) {
  uint32_t n = 0;
  if (!read_u32(data, len, off, n) || n > len - off) return false;
  s.assign(reinterpret_cast<const char*>(data + off), n);
  off += n;
  return true;
}

std::string format_step_name(uint64_t step) {
  std::ostringstream oss;
  oss << "step_" << std::setw(8) << std::setfill('0') << step;
  return oss.str();
}

void fsync_file_path(const std::filesystem::path& p, bool enabled) {
  if (!enabled) return;
  int fd = ::open(p.c_str(), O_RDONLY);
  if (fd >= 0) {
    ::fsync(fd);
    ::close(fd);
  }
}

void write_file_atomic(
    const std::filesystem::path& target, const std::string& content, bool fsync_enabled) {
  static std::atomic<uint64_t> tmp_seq{0};
  auto tmp = target;
  tmp += ".tmp." + std::to_string(::getpid()) + "." +
         std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
  int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) {
    throw std::runtime_error("AsyncCheckpointer: failed to open " + tmp.string());
  }
  try {
    write_all_fd(fd, content.data(), content.size());
    if (fsync_enabled && ::fsync(fd) != 0) {
      throw std::runtime_error("AsyncCheckpointer: fsync() failed on " + tmp.string());
    }
  } catch (...) {
    ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    throw;
  }
  ::close(fd);
  std::filesystem::rename(tmp, target);
}

} // namespace

uint32_t crc32_ieee(const void* data, size_t len) noexcept {
  if (len == 0 || data == nullptr) return 0U;
  const auto& tbl = crc32_table();
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = 0xFFFFFFFFU;
  for (size_t i = 0; i < len; ++i) {
    crc = tbl[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFU;
}

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept {
  Sha256Ctx ctx;
  ctx.update(static_cast<const uint8_t*>(data), len);
  return ctx.finish();
}

std::string sha256_hex(const void* data, size_t len) {
  return bytes_to_hex(sha256_bytes(data, len));
}

// ---------------------------------------------------------------------------
// AsyncCheckpointer implementation
// ---------------------------------------------------------------------------
AsyncCheckpointer::AsyncCheckpointer(
    std::filesystem::path root_dir, bool fsync_enabled, TraceLogger* trace_logger)
    : root_dir_(std::move(root_dir)), fsync_enabled_(fsync_enabled), trace_(trace_logger) {
  std::filesystem::create_directories(root_dir_);
  if (trace_) {
    trace_->set_thread_name(0, 1, "TrainLoop (Foreground)");
    trace_->set_thread_name(0, 2, "AsyncCheckpointer (Background Writer)");
  }
  writer_thread_ = std::thread([this]() { writer_loop(); });
}

AsyncCheckpointer::~AsyncCheckpointer() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_worker_.notify_all();
  if (writer_thread_.joinable()) {
    writer_thread_.join();
  }
}

std::filesystem::path AsyncCheckpointer::step_dir_path(
    const std::filesystem::path& root_dir, uint64_t step) {
  return root_dir / format_step_name(step);
}

std::filesystem::path AsyncCheckpointer::shard_file_path(
    const std::filesystem::path& root_dir, uint64_t step, int rank) {
  return step_dir_path(root_dir, step) / ("rank_" + std::to_string(rank) + ".mgckpt");
}

CheckpointSaveStats AsyncCheckpointer::save_async(
    uint64_t step, int rank, const std::vector<TensorView>& tensors) {
  const auto t0 = std::chrono::steady_clock::now();
  const double trace_start = trace_ ? trace_->now_us() : 0.0;

  // Validate tensor descriptors and total payload size before claiming a slot.
  size_t total_bytes = 0;
  for (const auto& t : tensors) {
    if (t.num_bytes > 0 && t.data == nullptr) {
      throw std::invalid_argument(
          "AsyncCheckpointer: tensor '" + t.name + "' has null data with non-zero num_bytes");
    }
    if (t.num_bytes > std::numeric_limits<size_t>::max() - total_bytes) {
      throw std::overflow_error("AsyncCheckpointer: total tensor payload size overflow");
    }
    total_bytes += t.num_bytes;
  }

  // 1. Acquire a free host-RAM staging slot (zero wait unless both slots are flushing).
  int slot_idx = 0;
  {
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [&]() {
      if (worker_error_) return true;
      return slots_[0].state == HostSlot::State::Free ||
             slots_[1].state == HostSlot::State::Free;
    });
    if (worker_error_) {
      std::exception_ptr err = worker_error_;
      worker_error_ = nullptr;
      std::rethrow_exception(err);
    }
    if (slots_[next_slot_].state == HostSlot::State::Free) {
      slot_idx = next_slot_;
    } else {
      slot_idx = 1 - next_slot_;
    }
    next_slot_ = 1 - slot_idx;
    // Mark temporarily owned by producer (Writing prevents worker from touching it).
    slots_[slot_idx].state = HostSlot::State::Writing;
  }

  // RAII guard ensures any exception during host-RAM staging returns the slot to Free
  // so wait_all() and ~AsyncCheckpointer() can never deadlock.
  bool handed_off = false;
  struct SlotRollbackGuard {
    AsyncCheckpointer* self;
    int idx;
    bool* committed;
    ~SlotRollbackGuard() {
      if (!*committed) {
        {
          std::lock_guard<std::mutex> lock(self->mu_);
          self->slots_[idx].state = HostSlot::State::Free;
        }
        self->cv_done_.notify_all();
      }
    }
  } rollback_guard{this, slot_idx, &handed_off};

  // 2. Snapshot tensor bytes into host-RAM staging buffer WITHOUT holding mutex!
  HostSlot& slot = slots_[slot_idx];
  slot.step = step;
  slot.rank = rank;
  slot.metas.clear();
  slot.metas.reserve(tensors.size());
  slot.payload.resize(total_bytes);

  size_t off = 0;
  for (const auto& t : tensors) {
    TensorMeta m;
    m.name = t.name;
    m.dtype = t.dtype;
    m.shape = t.shape;
    m.offset = off;
    m.num_bytes = t.num_bytes;
    m.crc32 = 0; // Computed off the training path in the background writer thread!
    if (t.num_bytes > 0) {
      std::memcpy(slot.payload.data() + off, t.data, t.num_bytes);
    }
    off += t.num_bytes;
    slot.metas.push_back(std::move(m));
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double stall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  slot.enqueue_stall_ms = stall_ms;

  if (trace_) {
    trace_->add_complete(
        "ckpt_snapshot_memcpy_step" + std::to_string(step),
        "checkpoint",
        0,
        1,
        trace_start,
        stall_ms * 1000.0,
        "{\"bytes\":" + std::to_string(total_bytes) + ",\"slot\":" + std::to_string(slot_idx) + "}");
  }

  // 3. Hand slot off to background writer thread and return immediately!
  {
    std::lock_guard<std::mutex> lock(mu_);
    slot.state = HostSlot::State::Ready;
    ready_queue_.push_back(slot_idx);
    handed_off = true;
  }
  cv_worker_.notify_one();

  CheckpointSaveStats st;
  st.step = step;
  st.rank = rank;
  st.total_bytes = total_bytes;
  st.stall_ms = stall_ms;
  st.async_mode = true;
  return st;
}

CheckpointSaveStats AsyncCheckpointer::save_sync(
    uint64_t step, int rank, const std::vector<TensorView>& tensors) {
  const auto t0 = std::chrono::steady_clock::now();
  const double trace_start = trace_ ? trace_->now_us() : 0.0;

  size_t total_bytes = 0;
  for (const auto& t : tensors) {
    if (t.num_bytes > 0 && t.data == nullptr) {
      throw std::invalid_argument(
          "AsyncCheckpointer: tensor '" + t.name + "' has null data with non-zero num_bytes");
    }
    if (t.num_bytes > std::numeric_limits<size_t>::max() - total_bytes) {
      throw std::overflow_error("AsyncCheckpointer: total tensor payload size overflow");
    }
    total_bytes += t.num_bytes;
  }

  std::vector<TensorMeta> metas;
  metas.reserve(tensors.size());
  std::vector<uint8_t> payload(total_bytes);
  size_t off = 0;
  for (const auto& t : tensors) {
    TensorMeta m;
    m.name = t.name;
    m.dtype = t.dtype;
    m.shape = t.shape;
    m.offset = off;
    m.num_bytes = t.num_bytes;
    if (t.num_bytes > 0) {
      std::memcpy(payload.data() + off, t.data, t.num_bytes);
    }
    off += t.num_bytes;
    metas.push_back(std::move(m));
  }

  auto stats = flush_payload_to_disk(step, rank, metas, payload, 0.0, false);
  const auto t1 = std::chrono::steady_clock::now();
  stats.stall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  stats.flush_ms = stats.stall_ms;

  if (trace_) {
    trace_->add_complete(
        "ckpt_sync_stall_step" + std::to_string(step),
        "checkpoint",
        0,
        1,
        trace_start,
        stats.stall_ms * 1000.0,
        "{\"bytes\":" + std::to_string(total_bytes) + "}");
  }
  return stats;
}

void AsyncCheckpointer::wait_all() {
  std::unique_lock<std::mutex> lock(mu_);
  cv_done_.wait(lock, [&]() {
    return ready_queue_.empty() && slots_[0].state == HostSlot::State::Free &&
           slots_[1].state == HostSlot::State::Free;
  });
  if (worker_error_) {
    std::exception_ptr err = worker_error_;
    worker_error_ = nullptr;
    std::rethrow_exception(err);
  }
}

std::vector<CheckpointSaveStats> AsyncCheckpointer::completed_stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  return completed_;
}

void AsyncCheckpointer::writer_loop() {
  while (true) {
    int slot_idx = -1;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_worker_.wait(lock, [&]() { return stop_ || !ready_queue_.empty(); });
      if (ready_queue_.empty()) {
        if (stop_) return;
        continue;
      }
      slot_idx = ready_queue_.front();
      ready_queue_.erase(ready_queue_.begin());
      slots_[slot_idx].state = HostSlot::State::Writing;
    }

    HostSlot& slot = slots_[slot_idx];
    try {
      auto stats = flush_payload_to_disk(
          slot.step, slot.rank, slot.metas, slot.payload, slot.enqueue_stall_ms, true);
      {
        std::lock_guard<std::mutex> lock(mu_);
        completed_.push_back(std::move(stats));
        slot.state = HostSlot::State::Free;
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu_);
      worker_error_ = std::current_exception();
      slot.state = HostSlot::State::Free;
    }
    cv_done_.notify_all();
  }
}

CheckpointSaveStats AsyncCheckpointer::flush_payload_to_disk(
    uint64_t step,
    int rank,
    std::vector<TensorMeta>& metas,
    const std::vector<uint8_t>& payload,
    double stall_ms,
    bool async_mode) {
  const auto t0 = std::chrono::steady_clock::now();
  const double trace_start = trace_ ? trace_->now_us() : 0.0;

  // 1. Compute per-tensor IEEE CRC32 + full-shard CRC32 + SHA-256 (SDC protection).
  for (auto& m : metas) {
    m.crc32 = crc32_ieee(payload.data() + m.offset, m.num_bytes);
  }
  const uint32_t shard_crc = crc32_ieee(payload.data(), payload.size());
  const auto shard_sha = sha256_bytes(payload.data(), payload.size());
  const std::string shard_sha_str = bytes_to_hex(shard_sha);

  // Serialize tensor metadata table
  std::vector<uint8_t> meta_buf;
  meta_buf.reserve(metas.size() * 64);
  for (const auto& m : metas) {
    write_str(meta_buf, m.name);
    write_str(meta_buf, m.dtype);
    write_u32(meta_buf, static_cast<uint32_t>(m.shape.size()));
    for (int64_t dim : m.shape) write_i64(meta_buf, dim);
    write_u64(meta_buf, m.offset);
    write_u64(meta_buf, m.num_bytes);
    write_u32(meta_buf, m.crc32);
  }

  ShardFileHeader hdr{};
  std::memcpy(hdr.magic, kShardMagic, sizeof(kShardMagic));
  hdr.version = 1;
  hdr.rank = static_cast<uint32_t>(rank);
  hdr.step = step;
  hdr.num_tensors = metas.size();
  hdr.meta_bytes = meta_buf.size();
  hdr.payload_bytes = payload.size();
  hdr.payload_crc32 = shard_crc;
  hdr.header_crc32 = 0;
  std::memcpy(hdr.payload_sha256, shard_sha.data(), 32);
  hdr.header_crc32 = crc32_ieee(&hdr, sizeof(hdr));

  // 2. Write shard file into crash-isolated temporary staging directory / file.
  const std::filesystem::path final_dir = step_dir_path(root_dir_, step);
  const std::filesystem::path tmp_dir =
      root_dir_ / (format_step_name(step) + "_r" + std::to_string(rank) + ".tmp");

  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path tmp_shard = tmp_dir / ("rank_" + std::to_string(rank) + ".mgckpt");

  int fd = ::open(tmp_shard.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) {
    throw std::runtime_error("AsyncCheckpointer: failed to create " + tmp_shard.string());
  }
  try {
    write_all_fd(fd, &hdr, sizeof(hdr));
    if (!meta_buf.empty()) write_all_fd(fd, meta_buf.data(), meta_buf.size());
    if (!payload.empty()) write_all_fd(fd, payload.data(), payload.size());
    if (fsync_enabled_ && ::fsync(fd) != 0) {
      throw std::runtime_error("AsyncCheckpointer: fsync() failed on " + tmp_shard.string());
    }
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);

  // 3. Atomic commit: move verified shard into committed step dir + atomic manifest.
  //    Single-rank case atomically renames the whole directory; multi-rank case
  //    atomically renames each rank's shard file into step_dir and writes rank manifest.
  std::filesystem::create_directories(final_dir);
  const std::filesystem::path final_shard = final_dir / ("rank_" + std::to_string(rank) + ".mgckpt");
  std::filesystem::rename(tmp_shard, final_shard);

  std::ostringstream manifest;
  manifest << "{\n"
           << "  \"step\": " << step << ",\n"
           << "  \"rank\": " << rank << ",\n"
           << "  \"payload_bytes\": " << payload.size() << ",\n"
           << "  \"crc32\": \"" << std::hex << std::setw(8) << std::setfill('0') << shard_crc
           << std::dec << "\",\n"
           << "  \"sha256\": \"" << shard_sha_str << "\",\n"
           << "  \"num_tensors\": " << metas.size() << "\n"
           << "}\n";
  write_file_atomic(
      final_dir / ("manifest_rank_" + std::to_string(rank) + ".json"),
      manifest.str(),
      fsync_enabled_);
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);

  if (rank == 0) {
    std::ostringstream latest;
    latest << "{\"latest_step\": " << step << "}\n";
    write_file_atomic(root_dir_ / "latest.json", latest.str(), fsync_enabled_);
  }
  fsync_file_path(final_dir, fsync_enabled_);

  const auto t1 = std::chrono::steady_clock::now();
  const double flush_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (trace_ && async_mode) {
    trace_->add_complete(
        "ckpt_bg_hash_write_fsync_step" + std::to_string(step),
        "checkpoint",
        0,
        2,
        trace_start,
        flush_ms * 1000.0,
        "{\"bytes\":" + std::to_string(payload.size()) + "}");
  }

  CheckpointSaveStats st;
  st.step = step;
  st.rank = rank;
  st.total_bytes = payload.size();
  st.stall_ms = stall_ms;
  st.flush_ms = flush_ms;
  st.throughput_mbps =
      flush_ms > 0.0 ? (static_cast<double>(payload.size()) / (1024.0 * 1024.0)) / (flush_ms / 1000.0)
                     : 0.0;
  st.shard_crc32 = shard_crc;
  st.shard_sha256 = shard_sha_str;
  st.async_mode = async_mode;
  return st;
}

CheckpointLoadResult AsyncCheckpointer::load_and_verify(
    const std::filesystem::path& root_dir, uint64_t step, int rank, bool verify_sha256) {
  CheckpointLoadResult res;
  res.step = step;
  res.rank = rank;

  const auto path = shard_file_path(root_dir, step, rank);
  std::error_code sz_ec;
  const uint64_t disk_size = std::filesystem::file_size(path, sz_ec);
  if (sz_ec) {
    res.error_message = "Checkpoint shard not found: " + path.string();
    return res;
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    res.error_message = "Checkpoint shard not found: " + path.string();
    return res;
  }

  ShardFileHeader hdr{};
  if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
    res.error_message = "Truncated checkpoint shard header";
    return res;
  }
  if (std::memcmp(hdr.magic, kShardMagic, sizeof(kShardMagic)) != 0 || hdr.version != 1) {
    res.error_message = "Invalid checkpoint shard magic or version";
    return res;
  }

  const uint32_t expected_hdr_crc = hdr.header_crc32;
  ShardFileHeader hdr_copy = hdr;
  hdr_copy.header_crc32 = 0;
  if (crc32_ieee(&hdr_copy, sizeof(hdr_copy)) != expected_hdr_crc) {
    res.error_message = "Header CRC32 mismatch (header corrupted)";
    return res;
  }

  if (hdr.step != step || hdr.rank != static_cast<uint32_t>(rank)) {
    res.error_message =
        "Header identity mismatch (expected step=" + std::to_string(step) +
        ", rank=" + std::to_string(rank) + ", got step=" + std::to_string(hdr.step) +
        ", rank=" + std::to_string(hdr.rank) + ")";
    return res;
  }

  // Validate declared section sizes against actual on-disk file size before allocating.
  if (hdr.meta_bytes > disk_size || hdr.payload_bytes > disk_size ||
      sizeof(hdr) > disk_size - hdr.meta_bytes ||
      hdr.payload_bytes != disk_size - sizeof(hdr) - hdr.meta_bytes) {
    res.error_message = "Checkpoint shard size mismatch (truncated or trailing bytes)";
    return res;
  }

  // Each serialized TensorMeta occupies at least 32 bytes (2 len u32 + ndim u32 + off/len u64 + crc u32).
  if (hdr.num_tensors > hdr.meta_bytes / 32ULL) {
    res.error_message = "Corrupted header: num_tensors exceeds metadata capacity";
    return res;
  }

  std::vector<uint8_t> meta_buf(static_cast<size_t>(hdr.meta_bytes));
  if (hdr.meta_bytes > 0 && !in.read(reinterpret_cast<char*>(meta_buf.data()),
                                     static_cast<std::streamsize>(hdr.meta_bytes))) {
    res.error_message = "Truncated checkpoint metadata section";
    return res;
  }

  std::vector<uint8_t> payload(static_cast<size_t>(hdr.payload_bytes));
  if (hdr.payload_bytes > 0 && !in.read(reinterpret_cast<char*>(payload.data()),
                                        static_cast<std::streamsize>(hdr.payload_bytes))) {
    res.error_message = "Truncated checkpoint payload section";
    return res;
  }

  // Parse metadata table first so per-tensor CRC32 can pinpoint exact SDC tensor.
  size_t off = 0;
  std::vector<TensorMeta> metas;
  metas.reserve(static_cast<size_t>(hdr.num_tensors));
  for (uint64_t i = 0; i < hdr.num_tensors; ++i) {
    TensorMeta m;
    uint32_t ndim = 0;
    if (!read_str(meta_buf.data(), meta_buf.size(), off, m.name) ||
        !read_str(meta_buf.data(), meta_buf.size(), off, m.dtype) ||
        !read_u32(meta_buf.data(), meta_buf.size(), off, ndim) || ndim > 64U) {
      res.error_message = "Corrupted metadata table";
      return res;
    }
    m.shape.resize(ndim);
    for (uint32_t d = 0; d < ndim; ++d) {
      if (!read_i64(meta_buf.data(), meta_buf.size(), off, m.shape[d])) {
        res.error_message = "Corrupted tensor shape in metadata";
        return res;
      }
    }
    if (!read_u64(meta_buf.data(), meta_buf.size(), off, m.offset) ||
        !read_u64(meta_buf.data(), meta_buf.size(), off, m.num_bytes) ||
        !read_u32(meta_buf.data(), meta_buf.size(), off, m.crc32) ||
        m.offset > payload.size() || m.num_bytes > payload.size() - m.offset) {
      res.error_message = "Corrupted tensor bounds in metadata";
      return res;
    }
    metas.push_back(std::move(m));
  }
  if (off != meta_buf.size()) {
    res.error_message = "Corrupted metadata table (trailing unread bytes)";
    return res;
  }

  // Verify per-tensor CRC32 (pinpoints exact tensor affected by silent data corruption!)
  for (const auto& m : metas) {
    const uint8_t* ptr = m.num_bytes > 0 ? (payload.data() + m.offset) : nullptr;
    const uint32_t got_crc = crc32_ieee(ptr, static_cast<size_t>(m.num_bytes));
    if (got_crc != m.crc32) {
      res.corrupted_tensor = m.name;
      res.error_message =
          "SDC detected: per-tensor CRC32 mismatch on tensor '" + m.name + "'";
      return res;
    }
  }

  // Verify full-shard IEEE CRC32
  const uint32_t got_shard_crc =
      crc32_ieee(payload.empty() ? nullptr : payload.data(), payload.size());
  if (got_shard_crc != hdr.payload_crc32) {
    res.error_message = "SDC detected: shard CRC32 mismatch";
    return res;
  }

  // Verify cryptographic SHA-256 digest
  std::array<uint8_t, 32> expected_sha{};
  std::memcpy(expected_sha.data(), hdr.payload_sha256, 32);
  if (verify_sha256) {
    const auto got_sha = sha256_bytes(payload.empty() ? nullptr : payload.data(), payload.size());
    if (got_sha != expected_sha) {
      res.error_message = "SDC detected: shard SHA-256 digest mismatch";
      return res;
    }
  }

  res.tensors.reserve(metas.size());
  for (const auto& m : metas) {
    LoadedTensor lt;
    lt.name = m.name;
    lt.dtype = m.dtype;
    lt.shape = m.shape;
    lt.crc32 = m.crc32;
    lt.bytes.assign(
        payload.begin() + static_cast<std::ptrdiff_t>(m.offset),
        payload.begin() + static_cast<std::ptrdiff_t>(m.offset + m.num_bytes));
    res.tensors.push_back(std::move(lt));
  }

  res.ok = true;
  res.shard_crc32 = got_shard_crc;
  res.shard_sha256 = bytes_to_hex(expected_sha);
  return res;
}

bool AsyncCheckpointer::find_latest_committed_step(
    const std::filesystem::path& root_dir, uint64_t& out_step, int expected_world_size) {
  if (!std::filesystem::exists(root_dir)) return false;
  const int req_ranks = std::max(1, expected_world_size);

  auto step_is_complete = [&](const std::filesystem::path& dir) -> bool {
    for (int r = 0; r < req_ranks; ++r) {
      if (!std::filesystem::exists(dir / ("manifest_rank_" + std::to_string(r) + ".json"))) {
        return false;
      }
    }
    return true;
  };

  // Prefer atomically committed latest.json if present and complete for all expected ranks.
  const auto latest_path = root_dir / "latest.json";
  if (std::filesystem::exists(latest_path)) {
    std::ifstream in(latest_path);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto pos = content.find(':');
    if (pos != std::string::npos) {
      try {
        uint64_t step = std::stoull(content.substr(pos + 1));
        if (step_is_complete(step_dir_path(root_dir, step))) {
          out_step = step;
          return true;
        }
      } catch (...) {
      }
    }
  }

  // Fallback scan ignoring any uncommitted `.tmp` staging directories or partial multi-rank steps.
  bool found = false;
  uint64_t best = 0;
  for (const auto& entry : std::filesystem::directory_iterator(root_dir)) {
    if (!entry.is_directory()) continue;
    const std::string name = entry.path().filename().string();
    if (name.rfind("step_", 0) != 0 || name.find(".tmp") != std::string::npos) continue;
    if (!step_is_complete(entry.path())) continue;
    try {
      uint64_t step = std::stoull(name.substr(5));
      if (!found || step > best) {
        best = step;
        found = true;
      }
    } catch (...) {
    }
  }
  if (found) out_step = best;
  return found;
}

} // namespace meshgrad

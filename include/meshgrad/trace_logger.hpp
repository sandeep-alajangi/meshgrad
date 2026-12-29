#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace meshgrad {

/// Lightweight Chrome / Perfetto JSON trace event recorder ("traceEvents" format).
class TraceLogger {
 public:
  struct Event {
    std::string name;
    std::string cat;
    int pid = 0;
    int tid = 0;
    double ts_us = 0.0;
    double dur_us = 0.0;
    std::string args_json;
  };

  TraceLogger() : origin_ns_(steady_now_ns()) {}

  [[nodiscard]] double now_us() const noexcept {
    const int64_t delta_ns = steady_now_ns() - origin_ns_.load(std::memory_order_relaxed);
    return static_cast<double>(delta_ns) * 1e-3;
  }

  void add_complete(
      std::string name,
      std::string cat,
      int pid,
      int tid,
      double start_us,
      double dur_us,
      std::string args_json = "") {
    if (!std::isfinite(start_us)) start_us = 0.0;
    if (!std::isfinite(dur_us) || dur_us < 0.0) dur_us = 0.0;
    std::lock_guard<std::mutex> lock(mu_);
    events_.push_back(Event{
        std::move(name),
        std::move(cat),
        pid,
        tid,
        start_us,
        dur_us,
        std::move(args_json),
    });
  }

  void set_thread_name(int pid, int tid, std::string thread_name) {
    std::lock_guard<std::mutex> lock(mu_);
    meta_names_.push_back({pid, tid, std::move(thread_name)});
  }

  [[nodiscard]] size_t event_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return events_.size();
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    events_.clear();
    meta_names_.clear();
    origin_ns_.store(steady_now_ns(), std::memory_order_relaxed);
  }

  void write_json(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error("TraceLogger: failed to open " + path);
    }
    out << "{\"traceEvents\":[\n";
    bool first = true;
    for (const auto& m : meta_names_) {
      if (!first) out << ",\n";
      first = false;
      out << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":" << m.pid
          << ",\"tid\":" << m.tid << ",\"args\":{\"name\":\"" << escape_json(m.name) << "\"}}";
    }
    for (const auto& e : events_) {
      if (!first) out << ",\n";
      first = false;
      out << "{\"name\":\"" << escape_json(e.name) << "\",\"cat\":\"" << escape_json(e.cat)
          << "\",\"ph\":\"X\",\"pid\":" << e.pid << ",\"tid\":" << e.tid
          << ",\"ts\":" << e.ts_us << ",\"dur\":" << e.dur_us;
      if (!e.args_json.empty()) {
        out << ",\"args\":" << e.args_json;
      }
      out << "}";
    }
    out << "\n]}\n";
  }

 private:
  struct ThreadMeta {
    int pid;
    int tid;
    std::string name;
  };

  static int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  static std::string escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20U) {
            char buf[7];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
          } else {
            out.push_back(static_cast<char>(c));
          }
          break;
      }
    }
    return out;
  }

  std::atomic<int64_t> origin_ns_{0};
  mutable std::mutex mu_;
  std::vector<Event> events_;
  std::vector<ThreadMeta> meta_names_;
};

} // namespace meshgrad

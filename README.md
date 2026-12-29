# meshgrad

**A clean-room, C++20 distributed training collective library (`miniccl`), raw PyTorch 3D parallelism engine (ZeRO-FSDP, Megatron TP + Sequence Parallelism, 1F1B Pipeline Parallelism — zero `torch.distributed` / FSDP / DDP wrappers), and zero-stall double-buffered asynchronous checkpointer with IEEE CRC32 + FIPS 180-4 SHA-256 Silent Data Corruption (SDC) verification.**

Built from first principles in C++20 and Python using strictly open-source standards (**POSIX `shm_open`/`mmap`**, **non-blocking POSIX TCP sockets**, **C11 FFI ABI**, **PyTorch autograd**, **IEEE 802.3 CRC32**, **FIPS 180-4 SHA-256**, and **Chrome/Perfetto JSON**).

> **Companion Engineering Series:** [AI Infrastructure From First Principles — `sandeep-alajangi.github.io`](https://sandeep-alajangi.github.io/)

---

## Headline Measured Benchmarks (`Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · AVX2/FMA · 15.6 GiB RAM`)

All local numbers below were measured directly with `release-native` (`-O3 -march=native`, GCC 13.3.0) and Python 3.12 (`torch 2.16.0+cpu`) on a **CPU-only Linux x86_64 VM (4-core Intel Xeon @ 2.30 GHz, 15.6 GiB RAM — no NVIDIA GPU, no Apple Metal GPU)** and recorded verbatim in [`benchmarks/results/summary.json`](benchmarks/results/summary.json). Analytical models are explicitly labeled.

| Subsystem / Benchmark | Metric | Real Measured Result (`Linux x86_64 Xeon`) | Notes |
| :--- | :--- | ---: | :--- |
| **`miniccl` Ring & RHD AllReduce ($N=4$)** | Peak Bus BW (`2·(N-1)/N · M / t`) | **3.05 GB/s** (Ring 1 MiB) / **3.52 GB/s** (RHD 256 KiB) | 16 MiB: Ring **2.07 GB/s** vs. Tree **1.05 GB/s** (**1.97×** faster) |
| **Rabenseifner RHD vs. Ring ($N=8$ Small Msg)** | 4 KiB / 64 KiB median latency | **99.6 → 43.4 µs (2.29×)** / **161.6 → 74.9 µs (2.16×)** | $2\log_2(8)=6$ vs. $2(8-1)=14$ steps (theoretical $2.33\times$) |
| **Multi-Process POSIX SHM vs. TCP ($N=4$)** | 64 KiB / 1 MiB Ring Bus BW | **3.28 / 2.93 GB/s** (SHM) vs. **0.32 / 1.40 GB/s** (TCP) | **10.3×** (64 KiB) / **2.09×** (1 MiB) faster; zero leaked SHM on `SIGKILL` |
| **MoE All-to-All & Zipfian All-to-All-v ($N=4$)** | Peak Uniform / Skewed (50/25/15/10%) Bus BW | **5.00 GB/s** (`39.3 µs`, 256 KiB) / **3.58 GB/s** (`55.0 µs`) | In-place aliasing safe; 4.43 GB/s uniform at 1 MiB |
| **1F1B vs. GPipe Pipeline Parallel ($P=4$, PyTorch)** | Stage 0 peak activations ($M=32$) / parity | **4 vs. 32 (8.0× lower)** / **`0.00e+00` loss diff** | Real 4-process PyTorch; bubble tracks $(P-1)/(M+P-1)$ (`41.8% → 19.2%` at $M=16$) |
| **Raw ZeRO-FSDP ($N=4$, PyTorch + `miniccl`)** | Sharding / Prefetch overlap step time | **4.00× sharded** / **277.1 → 121.8 ms (2.28× faster)** | `< 1e-4` loss & weight parity vs. single-rank baseline |
| **Megatron TP + Sequence Parallelism ($N=2$)** | RMSNorm activation reduction / parity | **2.0× lower** / **`1.50e-05` loss diff** | Differentiable `AllGather`/`ReduceScatter` + norm grad sync |
| **Double-Buffered `AsyncCheckpointer` (`fsync=true`)** | Foreground stall (1 MiB / 16 MiB / 64 MiB) | **0.23 ms (160.2×)** / **4.20 ms (90.7×)** / **15.49 ms (99.7×)** | Sync: `36.9 / 380.7 / 1,544.7 ms`; catches 1-bit SDC & rank spoofing |
| **SDC Verification Overhead (64 MiB Shard)** | IEEE CRC32 / FIPS SHA-256 / Full Load+Verify | **297.4 MB/s** / **168.7 MB/s** / **938.0 ms** | Pinpoints exact corrupted tensor name before resume |
| **ETTR Scaling (Empirical & *Analytical Model*)** | 100-step empirical / *1,024–4,096 GPU model* | **20.2% → 88.8%** / ***86.0→95.6% (1K), 70.1→86.0% (4K)*** | *Cluster row is analytical Young–Daly formula, not GPU-measured* |
| **Real `SIGKILL` Elastic Restart Test** | Kill rank 2 mid-run → CRC32+SHA-256 restore | **6/6 steps `< 1e-4` parity**, **0 leaked SHM** | Verified under `pytest` (`8/8`), `ASan/UBSan`, and `TSan` |

---

## Architecture

```mermaid
flowchart TB
    subgraph Py["Python 3D Parallelism Layer (Raw PyTorch Autograd — Zero torch.distributed)"]
        MESH["DeviceMesh3D\n(TP innermost × DP middle × PP outermost)"]
        FSDP["RawFSDPModel + ShardedAdamW\n1/N_dp Flat Shards · Pipelined AllGather Prefetch"]
        TP["Megatron Column/RowParallelLinear\n+ SequenceParallelRMSNorm"]
        PP["Pipeline1F1BEngine\nWarmup → 1F1B Steady → Cooldown (+ GPipe baseline)"]
        PYCKPT["AsyncCheckpointerPy\nZero-Copy ctypes Tensor Bridge"]
    end

    subgraph ABI["C11 Shared FFI Library (libminiccl_c.so / .dylib)"]
        CABI["miniccl_c.h\nThread-Local Error Reporting · Zero Exceptions Across FFI"]
    end

    subgraph CPP["C++20 Core Engine (Zero External Dependencies)"]
        COLL["miniccl Collectives\nRing · Rabenseifner RHD · Binomial Tree\nReduceScatter · AllGather · Broadcast · MoE All-to-All(-v)"]
        SHM["RingArenaTransport\n128B-Aligned Lock-Free SPSC Rings\n(InProcess Heap & POSIX shm_open + mmap)"]
        TCP["TcpMeshTransport\nFull-Duplex Non-Blocking Sockets + poll()\nMSG_NOSIGNAL · Bounded Handshake"]
        CKPT["AsyncCheckpointer\n2-Slot Host-RAM Double Buffer\nBG Writer: Per-Tensor CRC32 + SHA-256 + fsync + Atomic Rename"]
        TRACE["TraceLogger\nAtomic origin_ns_ · Chrome / Perfetto JSON"]
    end

    MESH --> FSDP & TP & PP
    FSDP & TP & PP --> CABI
    PYCKPT --> CABI
    CABI --> COLL & CKPT
    COLL --> SHM & TCP
    CKPT --> TRACE
```

---

## Visual Benchmark Gallery (`Linux x86_64 · 4-core Intel Xeon`)

### 1. `miniccl` Collective Bus Bandwidth ($N=4$) & Rabenseifner RHD Small-Message Speedup ($N=8$)
![miniccl collective bandwidth and RHD small-message latency speedup](docs/assets/collective_bandwidth_and_rhd.png)

### 2. MoE All-to-All (Uniform & Zipfian Skew) & Inter-Process Transport Comparison
![MoE All-to-All throughput and InProcess vs POSIX SHM vs TCP comparison](docs/assets/moe_alltoall_and_transport.png)

### 3. Real 4-Process PyTorch 1F1B vs. GPipe Pipeline Parallelism
![1F1B vs GPipe bounded activation memory and bubble fraction](docs/assets/pipeline_1f1b_vs_gpipe.png)

### 4. Double-Buffered Async Checkpointer Stall Reduction, SDC Overhead & Analytical Young–Daly ETTR
![Async checkpointer stall reduction and analytical Young-Daly ETTR](docs/assets/async_checkpoint_and_ettr.png)

---

## 60-Second Quickstart & Reproduction

Requires **CMake ≥ 3.24**, **Ninja**, a **C++20 compiler** (GCC 12+/Clang 16+ on Linux, or Apple Clang 16+ on macOS), and **Python 3.10+** (`torch`, `pytest`, `numpy`, `matplotlib`) for the 3D-parallelism tests and charts.

```bash
git clone https://github.com/sandeep-alajangi/meshgrad.git
cd meshgrad

# 1. Build & run all C++ unit + concurrency + adversarial tests under ASan + UBSan
cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan --output-on-failure

# 2. Verify zero data races under ThreadSanitizer (lock-free SPSC rings, double-buffered checkpointer, TraceLogger)
cmake --preset debug-tsan && cmake --build --preset debug-tsan && ctest --preset debug-tsan --output-on-failure

# 3. Build release-native (-O3 -march=native / -mcpu=native) and run C++ tests
cmake --preset release-native && cmake --build --preset release-native && ctest --preset release-native --output-on-failure

# 4. Run real multi-process PyTorch 3D-parallelism parity & SIGKILL elastic-restart suite
PYTHONPATH=python pytest -v tests/test_3d_parity.py

# 5. Reproduce all local benchmarks, Perfetto trace, and publication-grade PNG charts
./build/release-native/meshgrad_bench benchmarks/results
PYTHONPATH=python python3 benchmarks/bench_3d_parallel.py benchmarks/results/summary.json
python3 benchmarks/plot_benchmarks.py benchmarks/results/summary.json docs/assets
```

### Portable Cloud Multi-GPU Validation (2×–8× NVIDIA CUDA / NCCL)

```bash
# Single-node smoke test (auto-detects CUDA or falls back cleanly to CPU)
PYTHONPATH=python python3 cloud/run_multigpu_bench.py --steps 5

# 4-GPU NVIDIA NCCL AllReduce + distributed training + C++ AsyncCheckpointer validation
PYTHONPATH=python torchrun --nproc_per_node=4 cloud/run_multigpu_bench.py \
    --mode nccl --dp-size 2 --tp-size 2 --pp-size 1 \
    --d-model 1024 --n-layers 12 --seq-len 512 --batch-size 8 --steps 10 \
    --out benchmarks/results/cloud_nccl_summary.json
```

---

## Learn From First Principles — Reading Guide

1. **Mathematical & Hardware Foundations** → [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md)
   - Hockney $\alpha$–$\beta$–$\gamma$ model, AllReduce lower bounds, Ring vs. Rabenseifner RHD vs. Tree complexity, ZeRO-FSDP $16\Psi/N_{\text{DP}}$ memory math, Megatron TP+SP equivalence, 1F1B vs. GPipe activation bounds, and Young–Daly ETTR derivations.
2. **System Architecture & Adversarial Hardening** → [`docs/DESIGN.md`](docs/DESIGN.md)
   - 128B-aligned lock-free SPSC arena layout, zero-leak POSIX SHM lifecycle, full-duplex TCP `poll()` transport, double-buffered `MGCKPT01` wire format, and full P0/P1 audit log.
3. **Reproducible Benchmarks & Methodology** → [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
   - Full raw tables from [`benchmarks/results/summary.json`](benchmarks/results/summary.json), Perfetto trace walkthrough ([`benchmarks/results/meshgrad_trace.json`](benchmarks/results/meshgrad_trace.json)), and cloud CUDA/NCCL instructions.
4. **Staff / Principal Interview Deep-Dive Q&A** → [`docs/DEEP_DIVE_QA.md`](docs/DEEP_DIVE_QA.md)
   - 12 hard systems questions grounded in real bugs and trade-offs encountered while engineering and auditing `meshgrad`.

### Commit-by-Commit Code Map

| Milestone | Key Files | What It Teaches |
| :--- | :--- | :--- |
| **M1 — `miniccl` Collectives & Transports** | [`miniccl.hpp`](include/meshgrad/miniccl.hpp), [`shm_transport.cpp`](src/miniccl/shm_transport.cpp), [`collectives.cpp`](src/miniccl/collectives.cpp), [`miniccl_c.cpp`](src/miniccl/miniccl_c.cpp) | Lock-free 128B-aligned SPSC rings, deadlock-free interleaved `sendrecv`, Ring / Rabenseifner RHD / Binomial Tree / MoE All-to-All(-v), POSIX SHM + TCP, `split()` |
| **M2 — Zero-Stall `AsyncCheckpointer` & ETTR** | [`async_checkpointer.hpp`](include/meshgrad/async_checkpointer.hpp), [`async_checkpointer.cpp`](src/checkpoint/async_checkpointer.cpp), [`trace_logger.hpp`](include/meshgrad/trace_logger.hpp) | 2-slot host-RAM double buffering, per-tensor + shard IEEE CRC32 & FIPS 180-4 SHA-256 SDC checks, crash-safe atomic commit, Young–Daly ETTR, Perfetto JSON |
| **M3 — Raw PyTorch 3D Parallelism** | [`comm.py`](python/meshgrad/comm.py), [`fsdp.py`](python/meshgrad/fsdp.py), [`tensor_parallel.py`](python/meshgrad/tensor_parallel.py), [`pipeline_parallel.py`](python/meshgrad/pipeline_parallel.py), [`model.py`](python/meshgrad/model.py) | `DeviceMesh3D`, raw ZeRO-FSDP with background prefetch, Megatron TP + SP autograd primitives, 1F1B & GPipe schedulers, `SIGKILL` elastic restart parity |
| **M4 — Adversarial Hardening, Benchmarks & Docs** | [`meshgrad_bench.cpp`](benchmarks/meshgrad_bench.cpp), [`bench_3d_parallel.py`](benchmarks/bench_3d_parallel.py), [`plot_benchmarks.py`](benchmarks/plot_benchmarks.py), [`run_multigpu_bench.py`](cloud/run_multigpu_bench.py), `docs/` | P0/P1 concurrency/security/overflow fixes + regression tests, reproducible Linux x86_64 benchmarks, 4 dark-theme charts, portable CUDA/NCCL harness, full Staff-level docs |

---

## Current Status & Roadmap (Next Steps)

- **Completed & Verified (`Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · AVX2/FMA · 15.6 GiB RAM`):**
  - Core C++20 `miniccl` collective runtime (InProcess, POSIX SHM, TCP), double-buffered `AsyncCheckpointer` with CRC32/SHA-256 SDC verification & ETTR model, raw PyTorch 3D parallelism (FSDP, Megatron TP+SP, 1F1B & GPipe PP), independent adversarial audit fixes (A1–A7), reproducible C++ + Python benchmark suite (`benchmarks/results/summary.json`, `meshgrad_trace.json`, 4 PNG charts), portable `cloud/run_multigpu_bench.py`, and full documentation suite (`FIRST_PRINCIPLES.md`, `DESIGN.md`, `BENCHMARKS.md`, `DEEP_DIVE_QA.md`).
  - **100% pass across all test suites** (`test_miniccl`, `test_checkpointer`, and `8/8` multi-process `pytest tests/test_3d_parity.py`) under `debug-asan` (ASan+UBSan), `debug-tsan` (TSan), and `release-native` with **0 compiler warnings**.
- **Exact Low-RAM Mac / Linux Verification Commands (works cleanly on 8–16 GiB RAM laptops/VMs with < 500 MiB peak RAM):**
  ```bash
  cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan --output-on-failure
  cmake --preset debug-tsan && cmake --build --preset debug-tsan && ctest --preset debug-tsan --output-on-failure
  cmake --preset release-native && cmake --build --preset release-native && ctest --preset release-native --output-on-failure
  PYTHONPATH=python pytest -v tests/test_3d_parity.py
  ./build/release-native/meshgrad_bench benchmarks/results
  ```
- **Next Steps (Cloud Multi-GPU Validation & Optional Extensions):**
  1. **Multi-GPU NVIDIA NVLink / NCCL Validation:** Run `torchrun --nproc_per_node=4 cloud/run_multigpu_bench.py --mode nccl --dp-size 2 --tp-size 2 --out benchmarks/results/cloud_nccl_summary.json` on an actual 2×–8× L4/A100/H100 node to record real NVLink/InfiniBand NCCL Bus BW and GPU-to-Host pinned async checkpoint timings alongside our Linux x86_64 Xeon baseline.
  2. **Interleaved 1F1B (Virtual Pipeline Stages) & Zero-Bubble Pipelining:** Extend `Pipeline1F1BEngine` to split each stage into $v$ virtual chunks (cutting bubble fraction by $v\times$) and separate activation-gradient ($B$) from weight-gradient ($W$) backward passes to fill remaining cooldown bubbles.
  3. **CUDA-Aware / RDMA `Transport` Backend:** Implement a `CudaIpcTransport` / `RdmaTransport` subclass behind `meshgrad::Transport` for direct GPU-to-GPU memory transfers without host staging.

---

## License

MIT License — see [`LICENSE`](LICENSE).

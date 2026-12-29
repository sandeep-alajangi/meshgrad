# `meshgrad` Reproducible Benchmarks & Methodology

All local measurements in this document were captured directly from [`benchmarks/results/summary.json`](../benchmarks/results/summary.json) using the `release-native` build (`-O3 -march=native`, GCC 13.3.0) and Python 3.12 (`torch 2.16.0+cpu`) on the actual host hardware below—zero fabricated estimates, zero mislabeled GPU claims.

---

## 1. Benchmark Hardware Profile & Methodology

| Field | Measured Host Specification |
| :--- | :--- |
| **Hardware Profile** | `Linux x86_64 · 4-core Intel(R) Xeon(R) CPU @ 2.30GHz (AVX2/FMA) · 15.6 GiB RAM` |
| **Accelerators** | **None** (CPU-only KVM VM; no NVIDIA CUDA GPU, no Apple Metal GPU) |
| **Compiler / Flags** | GCC 13.3.0, C++20, `-O3 -march=native -Wall -Wextra -Wpedantic -Wshadow -Wconversion` |
| **Python / PyTorch** | Python 3.12.16, PyTorch `2.16.0+cpu` (`torch.set_num_threads(1)` per worker process) |
| **Sanitizer Verification** | 100% pass across `debug-asan` (ASan+UBSan), `debug-tsan` (TSan), `release-native`, and `pytest` |

> **Honesty & Separation Note:** Every table below distinguishes **directly measured local Linux x86_64 numbers** from **analytical scaling formulas** (such as the Hockney $\alpha$–$\beta$ curve, analytical pipeline bubble $(P-1)/(M+P-1)$, and 64–4,096 GPU Young–Daly ETTR model). Multi-GPU NVIDIA NVLink/NCCL execution is provided via [`cloud/run_multigpu_bench.py`](../cloud/run_multigpu_bench.py) for dedicated CUDA hosts.

### Reproduce Everything End-to-End

```bash
# 1. Build release-native binary + C ABI shared library
cmake --preset release-native && cmake --build --preset release-native

# 2. Run C++20 collective, transport, MoE, and AsyncCheckpointer benchmarks + Perfetto trace
./build/release-native/meshgrad_bench benchmarks/results

# 3. Run real multi-process PyTorch 3D-parallelism benchmarks (merges into summary.json)
PYTHONPATH=python python3 benchmarks/bench_3d_parallel.py benchmarks/results/summary.json

# 4. Regenerate all 4 high-DPI PNG charts in docs/assets/
python3 benchmarks/plot_benchmarks.py benchmarks/results/summary.json docs/assets
```

---

## 2. `miniccl` AllReduce Sweep: Ring vs. Rabenseifner RHD vs. Binomial Tree

### 2.1 $N = 4$ Ranks (In-Process Lock-Free SPSC Arena, Measured)

Fitted Hockney model from $N=4$ Ring (`4 KiB` and `16 MiB`): $\alpha = 0.402\ \mu\text{s}$, $B = 2.07\ \text{GB/s}$.

| Payload | Ring Median (µs) | Ring Bus BW (GB/s) | RHD Median (µs) | RHD Bus BW (GB/s) | Tree Median (µs) | Tree Bus BW (GB/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 5.38 | 1.14 | **3.71** | **1.66** | 3.20 | 1.92 |
| 16 KiB | 18.28 | 1.34 | **13.85** | **1.77** | 18.42 | 1.33 |
| 64 KiB | 111.83 | 0.88 | **29.39** | **3.35** | 55.24 | 1.78 |
| 256 KiB | 251.33 | 1.56 | **111.79** | **3.52** | 262.27 | 1.50 |
| 1 MiB | **515.62** | **3.05** | 550.45 | 2.86 | 1,304.36 | 1.21 |
| 4 MiB | **2,997.59** | **2.10** | 3,209.70 | 1.96 | 4,259.27 | 1.48 |
| 16 MiB | **12,178.88** | **2.07** | 12,224.93 | 2.06 | 24,001.88 | 1.05 |

**Takeaways:**
- At **64 KiB–256 KiB**, **Rabenseifner RHD** hits **3.35–3.52 GB/s** bus bandwidth (`2.25×–3.81×` faster than Ring), validating `auto_crossover_bytes = 256 KiB`.
- At **1 MiB–16 MiB**, **Ring** and **RHD** match at **2.06–3.05 GB/s** while **Binomial Tree** collapses to **1.05 GB/s** (`1.97×` slower at 16 MiB) because Tree transfers the full payload at every tree level.

### 2.2 $N = 8$ Ranks Small-Message Latency: Rabenseifner RHD vs. Ring (Measured)

At $N = 8$, Ring requires $2(N-1) = 14$ steps while Rabenseifner RHD requires $2\log_2(N) = 6$ steps (theoretical step ratio $14/6 = 2.33\times$).

| Payload ($N=8$) | Ring Median (µs) | RHD Median (µs) | Tree Median (µs) | RHD vs. Ring Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 99.56 | **43.41** | 16.09 | **2.29×** |
| 16 KiB | 100.01 | **60.36** | 32.63 | **1.66×** |
| 64 KiB | 161.60 | **74.86** | 75.60 | **2.16×** |
| 256 KiB | 335.01 | **312.86** | 296.38 | **1.07×** |

![miniccl collective bandwidth and N=8 RHD vs Ring latency speedup](assets/collective_bandwidth_and_rhd.png)

---

## 3. Transport Backends & MoE All-to-All (`N = 4`, Measured)

### 3.1 Ring-AllReduce Across Transport Backends

| Payload | InProcess Arena (4 threads) | Multi-Process POSIX SHM (4 OS procs) | TCP Loopback (4 sockets) |
| ---: | ---: | ---: | ---: |
| 64 KiB | 111.83 µs (`0.88 GB/s`) | **29.97 µs (`3.28 GB/s`)** | 309.26 µs (`0.32 GB/s`) |
| 1 MiB | **515.62 µs (`3.05 GB/s`)** | 537.30 µs (`2.93 GB/s`) | 1,122.23 µs (`1.40 GB/s`) |
| 4 MiB | 2,997.59 µs (`2.10 GB/s`) | **2,944.12 µs (`2.14 GB/s`)** | 6,327.96 µs (`0.99 GB/s`) |
| 16 MiB | **12,178.88 µs (`2.07 GB/s`)** | 16,795.08 µs (`1.50 GB/s`) | — |

Real multi-process POSIX SHM (`shm_open` + `mmap`) achieves **2.93–3.28 GB/s** bus bandwidth—**2.09×–10.3×** faster than TCP loopback sockets at 64 KiB–1 MiB.

### 3.2 MoE All-to-All (Uniform) & Imbalanced Zipfian All-to-All-v (50/25/15/10% Skew)

| Mode | Total Bytes / Rank | Median Latency (µs) | p99 Latency (µs) | Bus BW: $\frac{N-1}{N} \frac{M}{t}$ (GB/s) |
| :--- | ---: | ---: | ---: | ---: |
| Uniform `all_to_all` | 64 KiB | 12.80 | 48.11 | 3.84 |
| Uniform `all_to_all` | 256 KiB | 39.32 | 140.08 | **5.00** |
| Uniform `all_to_all` | 1 MiB | 177.48 | 237.73 | 4.43 |
| Uniform `all_to_all` | 4 MiB | 1,482.57 | 1,696.45 | 2.12 |
| Uniform `all_to_all` | 16 MiB | 6,110.61 | 8,262.45 | 2.06 |
| Zipfian `all_to_all_v` | 256 KiB | 54.98 | 105.58 | **3.58** |
| Zipfian `all_to_all_v` | 1 MiB | 259.95 | 332.03 | 3.03 |
| Zipfian `all_to_all_v` | 4 MiB | 2,181.95 | 5,396.63 | 1.44 |

![MoE All-to-All throughput and transport comparison](assets/moe_alltoall_and_transport.png)

---

## 4. Real Multi-Process PyTorch 3D Parallelism Benchmarks (Measured)

All tests below ran real OS worker processes (`torch.set_num_threads(1)`) communicating exclusively through C++20 `libminiccl_c.so` POSIX shared memory.

### 4.1 1F1B vs. GPipe Pipeline Parallelism ($P = 4$ Stages, 8-Layer `MiniGPT`)

| Microbatches ($M$) | Analytical Bubble $\frac{P-1}{M+P-1}$ | Measured 1F1B Bubble | Measured GPipe Bubble | Stage 0 Peak Activations (1F1B vs. GPipe) | Activation Reduction | Loss Diff (1F1B vs. GPipe) |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 4 | 42.86% | 41.84% | 40.99% | **4** vs. 4 | 1.0× | `0.00e+00` |
| 8 | 27.27% | 27.76% | 27.98% | **4** vs. 8 | **2.0×** | `0.00e+00` |
| 16 | 15.79% | 19.20% | 28.54% | **4** vs. 16 | **4.0×** | `0.00e+00` |
| 32 | 8.57% | 29.36% | 22.92% | **4** vs. 32 | **8.0×** | `0.00e+00` |

*Note on $M=32$ bubble noise:* At $M=32$ on a 4-vCPU KVM VM, OS scheduler jitter across 4 active Python processes adds ~14–20 pp above the ideal zero-jitter $(P-1)/(M+P-1)$ lower bound, while the deterministic peak activation count `[4, 3, 2, 1]` vs. `[32, 32, 32, 32]` and `0.00e+00` loss parity hold exactly.

![Real 4-process PyTorch 1F1B vs GPipe pipeline parallelism benchmark](assets/pipeline_1f1b_vs_gpipe.png)

### 4.2 Raw FSDP ($N=4$) & Megatron TP + SP ($N=2$)

- **Raw FSDP ($N = 4$, 6-layer `MiniGPT`, `2,169,408` params):**
  - Exact parameter sharding: `2,169,408` $\to$ **`542,352` params/rank (`4.00×` reduction)** (plus `4.00×` reduction on `ShardedAdamW` $m, v$ states).
  - Median step latency: `277.10 ms` (no prefetch) $\to$ **`121.79 ms` (pipelined forward AllGather prefetch = `2.28×` faster)**.
- **Megatron TP vs. TP + Sequence Parallelism ($N = 2$):**
  - Median step latency: `46.60 ms` (TP) vs. `56.15 ms` (TP+SP) on small CPU tensors, with **`1.50e-05`** loss parity and **`2.0×`** RMSNorm sequence activation reduction (`32 -> 16` tokens/rank).

---

## 5. Double-Buffered `AsyncCheckpointer`, SDC Verification & ETTR

### 5.1 Foreground Training Stall & SDC Hash Verification Overhead (`fsync = true`, Measured)

| Shard Size | Sync Stall (ms) | Async Double-Buf Stall (ms) | Stall Speedup | BG Flush (ms) | IEEE CRC32 (ms / MB/s) | FIPS SHA-256 (ms / MB/s) | Full Load + SDC Verify (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 36.90 | **0.23** | **160.2×** | 33.76 | 3.36 / 297.5 | 5.77 / 173.4 | 13.12 |
| 4 MiB | 95.14 | **1.13** | **84.4×** | 95.18 | 13.30 / 300.8 | 23.72 / 168.7 | 58.70 |
| 16 MiB | 380.70 | **4.20** | **90.7×** | 371.52 | 60.57 / 264.2 | 128.91 / 124.1 | 235.13 |
| 64 MiB | 1,544.72 | **15.49** | **99.7×** | 1,500.05 | 215.18 / 297.4 | 379.37 / 168.7 | 938.01 |

- **Empirical 100-step `EttrTracker` (64 MiB shard every 10 steps, 40 ms step time):** Sync ETTR = **20.20%** $\to$ Async ETTR = **88.79%** (**+68.59 pp**).

### 5.2 Analytical Cluster-Scale Young–Daly ETTR Model (Analytical Formula, NOT Cluster-Measured)

Parameterized using $\text{MTBF}_1 = 1{,}000\text{ h/GPU}$, $T_{\text{restart}} = 120\text{ s}$, baseline synchronous stall $T_{\text{sync}} = 25.0\text{ s}$, and async stall $T_{\text{async}} = 25.0 / 99.725 = 0.2507\text{ s}$ (derived from our measured 64 MiB `99.7×` local stall reduction):

| Cluster Scale (GPUs) | Sync Young–Daly $T_c^*$ (s) | Async Young–Daly $T_c^*$ (s) | Analytical Sync ETTR | Analytical Async ETTR | ETTR Gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1,677.1 | 167.9 | 96.86% | **99.49%** | +2.63 pp |
| 256 | 838.5 | 84.0 | 93.44% | **98.57%** | +5.13 pp |
| 1,024 | 419.3 | 42.0 | 85.98% | **95.57%** | **+9.59 pp** |
| 2,048 | 296.5 | 29.7 | 79.44% | **92.09%** | **+12.65 pp** |
| 4,096 | 209.6 | 21.0 | 70.13% | **86.03%** | **+15.90 pp** |

![Async checkpointer stall reduction and analytical Young-Daly ETTR](assets/async_checkpoint_and_ettr.png)

---

## 6. Perfetto Trace Walkthrough

`./build/release-native/meshgrad_bench` emits [`benchmarks/results/meshgrad_trace.json`](../benchmarks/results/meshgrad_trace.json) in Chrome/Perfetto `"traceEvents"` format. Open it in [ui.perfetto.dev](https://ui.perfetto.dev/) to inspect:
- **Track 0 (`TrainLoop (Foreground)`):** Sub-5 ms `ckpt_snapshot_memcpy_stepXX` events vs. 380 ms `ckpt_sync_stall_stepXX` blocks.
- **Track 1 (`AsyncCheckpointer (Background Writer)`):** Overlapped `ckpt_bg_hash_write_fsync_stepXX` spans executing CRC32, SHA-256, `write()`, `fsync()`, and atomic `rename()` completely off the training critical path.
- **Track 2 (`miniccl Rank 0 (Collectives)`):** Microsecond `allreduce_ring` and `allreduce_rabenseifner` spans.

---

## 7. Cloud Multi-GPU NVIDIA Validation

To collect real multi-GPU NVIDIA NCCL / NVLink / CUDA D2H numbers on a 2×–8× L4/A100/H100 node:

```bash
# Single-node smoke test (runs on CUDA or auto-falls back to CPU)
PYTHONPATH=python python3 cloud/run_multigpu_bench.py --steps 5

# 4-GPU NVIDIA NCCL AllReduce + distributed training + C++ AsyncCheckpointer validation
PYTHONPATH=python torchrun --nproc_per_node=4 cloud/run_multigpu_bench.py \
    --mode nccl --dp-size 2 --tp-size 2 --pp-size 1 \
    --d-model 1024 --n-layers 12 --seq-len 512 --batch-size 8 --steps 10 \
    --out benchmarks/results/cloud_nccl_summary.json
```

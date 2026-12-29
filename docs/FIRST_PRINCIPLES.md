# First Principles of Distributed Training Collectives, 3D Parallelism, and Fault-Tolerant Checkpointing

This document derives the mathematical laws, hardware bounds, and algorithmic complexity governing `meshgrad` from first principles—without hiding behind framework abstractions (`torch.distributed`, `FSDP`, `Megatron-LM`, or `NCCL`).

---

## 1. Collective Communication Physics: The Hockney ($\alpha$–$\beta$–$\gamma$) Model

Every collective operation over $N$ ranks exchanging a payload of $M$ bytes is bounded by three physical constants of the interconnect and memory hierarchy:

- $\alpha$ (**startup/synchronization latency**, µs): fixed cost per message step (atomic doorbell/ring-head release-acquire, cache-line coherency bounce, kernel socket wakeup, or InfiniBand WQE doorbell).
- $\beta = 1 / B$ (**inverse link bandwidth**, µs/byte): time per byte transferred over one rank's unidirectional link of effective bandwidth $B$ (GB/s).
- $\gamma$ (**compute reduction cost**, µs/byte): time per byte to execute element-wise reductions (`Sum`, `Avg`, `Max`, `Min`).

### 1.1 Bandwidth-Optimal Lower Bound for AllReduce

To compute an AllReduce of an $M$-byte vector across $N$ ranks, every rank must:
1. Contribute at least $\frac{N-1}{N} M$ bytes of local partial data to peers (Reduce-Scatter phase), and
2. Receive at least $\frac{N-1}{N} M$ bytes of fully reduced shards from peers (AllGather phase).

Therefore, **no algorithm can move fewer than**
$$V_{\min}(N, M) = 2 \frac{N-1}{N} M \quad \text{bytes per rank}.$$

This motivates NCCL's industry-standard **Bus Bandwidth** metric, which normalizes measured algorithmic bandwidth ($\text{algbw} = M / T$) by the topology-independent optimal traffic factor so measurements can be compared directly against physical hardware link bandwidth $B$:
$$\text{busbw}_{\text{AllReduce}} = 2 \frac{N-1}{N} \cdot \frac{M}{T}, \qquad \text{busbw}_{\text{RS / AG / A2A}} = \frac{N-1}{N} \cdot \frac{M}{T}.$$

### 1.2 Algorithm Complexity Comparison

| Algorithm | Steps (Latency Term) | Volume per Rank (Bandwidth Term) | Compute Term | Optimal Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Ring AllReduce** | $2(N-1)\,\alpha$ | $2\frac{N-1}{N} \frac{M}{B}$ | $\frac{N-1}{N} M \gamma$ | Large payloads ($M \gg N \alpha B$), arbitrary $N$ |
| **Rabenseifner RHD** ($N = 2^p$) | $2\log_2(N)\,\alpha$ | $2\frac{N-1}{N} \frac{M}{B}$ | $\frac{N-1}{N} M \gamma$ | Latency- **and** bandwidth-optimal! Crushes Ring at small/medium $M$ |
| **Binomial Tree** (Reduce + Bcast) | $2\lceil\log_2 N\rceil\,\alpha$ | $2\lceil\log_2 N\rceil \frac{M}{B}$ | $\lceil\log_2 N\rceil M \gamma$ | Ultra-small payloads ($M < N \cdot \text{sizeof}(T)$), root-centric sync |
| **MoE All-to-All** (Uniform) | $(N-1)\,\alpha$ | $\frac{N-1}{N} \frac{M}{B}$ | $0$ | Sparse Mixture-of-Experts token dispatch/combine |

#### Why Rabenseifner Recursive Halving-Doubling (RHD) Dominates Small/Medium Payloads
At $N = 8$ ranks:
- **Ring** executes $2(N-1) = 14$ sequential steps.
- **Rabenseifner RHD** executes $2\log_2(N) = 6$ steps ($2.33\times$ fewer latency barriers!) while transferring the **exact same total volume** $2\frac{7}{8}M$:
  $$\sum_{k=1}^{\log_2 N} \frac{M}{2^k} = M \left(1 - \frac{1}{N}\right) = \frac{N-1}{N} M$$
  in Phase 1 (Recursive Halving Reduce-Scatter) and again in Phase 2 (Recursive Doubling AllGather).
- For non-power-of-two $N$ ($N = 2^p + r$), `miniccl` applies Rabenseifner's standard power-of-2 folding: extra ranks $[2^p, N)$ fold into $[0, r)$, run exact RHD over $2^p$ ranks, divide by $N$ (for `Avg`), and unfold back in $2$ extra steps.
- For ultra-small payloads ($M / \text{sizeof}(T) < N$), `miniccl` switches to full-buffer Recursive Doubling in $\log_2 N$ steps.

#### Why Binomial Tree Fails at Large Payloads
Tree AllReduce sends the **full** $M$-byte buffer at every level of the tree, inflating bandwidth traffic by a factor of $\frac{\log_2 N}{(N-1)/N}$ (e.g., $3.43\times$ more bytes than Ring/RHD at $N=8$).

### 1.3 Deadlock-Free Streaming Over Bounded SPSC Ring Buffers

When two peers exchange $M \gg C_{\text{ring}}$ bytes simultaneously (where $C_{\text{ring}} = 2 \cdot \text{slot\_bytes}$ is the bounded SPSC ring capacity), naive blocking `send()` followed by `recv()` **deadlocks** once both outbound rings fill.

`miniccl` eliminates this class of deadlock unconditionally via **interleaved non-blocking `sendrecv` progress**:
1. Both `RingArenaTransport` (lock-free SPSC rings over InProcess heap or POSIX SHM) and `TcpMeshTransport` (non-blocking sockets + `poll(POLLIN | POLLOUT)`) advance `try_push_chunk(dst)` and `try_pop_chunk(src)` in the same progress loop.
2. As long as each collective schedules a valid permutation (no cyclic wait without matching send/recv), forward progress is mathematically guaranteed for **any** payload size $M \in [0, \infty)$ regardless of ring slot size.

---

## 2. Memory Physics of 3D Parallelism ($\text{DP} \times \text{TP} \times \text{PP}$)

Consider a Transformer with $\Psi$ parameters trained in mixed precision (BF16/FP16 weights & gradients, FP32 master weights & AdamW momentum/variance states $m, v$), or pure FP32 (`meshgrad` parity mode):

| State Component | Mixed-Precision (BF16 + FP32 AdamW) | Pure FP32 (`meshgrad` Parity) |
| :--- | :---: | :---: |
| Parameters $\theta$ | $2\Psi$ (BF16) + $4\Psi$ (FP32 master) | $4\Psi$ |
| Gradients $\nabla\theta$ | $2\Psi$ (or $4\Psi$ FP32 accum) | $4\Psi$ |
| AdamW States ($m, v$) | $8\Psi$ (FP32 $m, v$) | $8\Psi$ |
| **Total Static Model State** | **$16\Psi$ bytes** | **$16\Psi$ bytes** |

A 70B parameter model requires $16 \times 70\text{B} = 1.12\text{ TB}$ of static state alone—before storing a single activation!

### 2.1 ZeRO-3 / FSDP (Data Parallelism, $N_{\text{DP}}$)

Standard DDP replicates all $16\Psi$ bytes on every rank and runs a single Ring-AllReduce of gradients ($2\frac{N_{\text{DP}}-1}{N_{\text{DP}}} \cdot 4\Psi$ bytes).

**FSDP (`RawFSDPModel`)** partitions parameters, gradients, and AdamW states $1/N_{\text{DP}}$ per rank:
- **Permanent state per rank:** $\frac{16\Psi}{N_{\text{DP}}}$ bytes (plus one transient unsharded block during forward/backward).
- **Communication volume:**
  - Forward: AllGather unit weights $\to \frac{N_{\text{DP}}-1}{N_{\text{DP}}} \Psi_{\text{bytes}}$.
  - Backward: AllGather unit weights (if discarded) + ReduceScatter(`Avg`) gradients $\to 2\frac{N_{\text{DP}}-1}{N_{\text{DP}}} \Psi_{\text{bytes}}$.
  - Total FSDP communication is $1.5\times$ DDP (or $1.0\times$ if retaining weights during backward as in ZeRO-2 / `meshgrad`'s `_FSDPAllGatherFn`), **hidden behind compute** by pipelining block $l+1$'s `AllGather` on a background prefetch thread while block $l$ executes GEMMs!

### 2.2 Megatron Tensor Parallelism + Sequence Parallelism ($N_{\text{TP}}$)

Splitting an MLP $Y = \text{GeLU}(X W_1) W_2$ or Attention block along the hidden/head dimension requires only **two collectives per Transformer block** (one in Attention, one in MLP) with zero intermediate communication:
- **Column-Parallel Linear** ($W_1 = [W_{1,0} \mid \dots \mid W_{1,T-1}]$):
  - Forward: $f(X) = X$ (identity); each rank computes $H_i = X W_{1,i}^T$ locally; element-wise $\text{GeLU}(H_i)$ requires **no communication**!
  - Backward: $f^*(\nabla X) = \text{AllReduce}_{\text{Sum}}(\nabla X_i)$.
- **Row-Parallel Linear** ($W_2 = [W_{2,0}; \dots; W_{2,T-1}]$):
  - Forward: each rank computes $Y_i = H_i W_{2,i}^T$; $g(Y_i) = \text{AllReduce}_{\text{Sum}}(Y_i)$.
  - Backward: $g^*(\nabla Y) = \nabla Y$ (identity).

**Sequence Parallelism (SP, Korthikanti et al. 2022):**
In standard TP, activations inside RMSNorm/LayerNorm and residual connections ($[S, B, H]$) are **replicated** across all $N_{\text{TP}}$ ranks. Because $\text{AllReduce} \equiv \text{ReduceScatter} \circ \text{AllGather}$ with the **exact same byte volume** $2\frac{T-1}{T} M$:
- Replace RowParallel's `AllReduce` with `ReduceScatter` along sequence dim $0$: output becomes $[S/T, B, H]$.
- Execute RMSNorm and residuals on the $1/T$ sequence shard (reducing non-GEMM activation memory by **$N_{\text{TP}}\times$** with **zero extra communication bytes**!).
- Replace ColumnParallel's identity $f$ with `AllGather` along dim $0$ ($[S/T, B, H] \to [S, B, H]$).
- Wrap replicated RMSNorm weights in $f$ (`_CopyToModelParallelRegion`) so backward AllReduces norm weight gradients across TP ranks, keeping weights bit-consistent!

### 2.3 1F1B Pipeline Parallelism ($N_{\text{PP}} = P$, Microbatches $M$)

Splitting $L$ Transformer layers across $P$ stages cuts model state by $P\times$, with point-to-point activation transfers of size $S \cdot B_{\text{mb}} \cdot H \cdot \text{sizeof}(T)$ between adjacent stages.

For a batch split into $M$ microbatches, assuming uniform forward time $t_f$ and backward time $t_b$:
- **GPipe Schedule** (all $M$ forwards, then all $M$ backwards):
  - Pipeline bubble fraction:
    $$f_{\text{bubble}} = \frac{(P-1)(t_f + t_b)}{(M + P - 1)(t_f + t_b)} = \frac{P - 1}{M + P - 1}.$$
  - **Fatal flaw:** Stage $0$ must retain activations for **all $M$ microbatches** in flight simultaneously $\implies O(M)$ activation memory! Increasing $M$ to shrink the bubble blows up VRAM!
- **1F1B (One-Forward-One-Backward) Schedule** (`Pipeline1F1BEngine`):
  1. **Warmup:** Stage $r$ runs $w_r = \min(M, P - 1 - r)$ forward-only microbatches.
  2. **Steady-State:** Stage $r$ runs $M - w_r$ strictly alternating `1 Forward -> 1 Backward` steps, immediately freeing each microbatch's activation graph after its backward pass.
  3. **Cooldown:** Stage $r$ drains the remaining $w_r$ backward microbatches.
  - **Exact same bubble fraction:** $f_{\text{bubble}} = \frac{P - 1}{M + P - 1}$.
  - **Bounded peak activation memory:** Stage $r$ holds at most $P - r$ in-flight microbatches ($O(P)$, completely independent of $M$!). For $P = 4, M = 32$, 1F1B cuts Stage 0 activation memory by **$8\times$** compared to GPipe while producing mathematically identical gradients!

---

## 3. Fault-Tolerant Checkpointing Physics: Young–Daly & ETTR

At frontier cluster scale ($N_{\text{GPU}} \in [1024, 16384]$), hardware failures are routine, not exceptional. If each GPU has independent Mean Time Between Failures $\text{MTBF}_1$ (typically $\sim 1{,}000\text{ hours}$ including HBM ECC, NVLink, NIC, and power faults), the cluster failure rate scales linearly:
$$\text{MTBF}_{\text{cluster}} = \frac{\text{MTBF}_1}{N_{\text{GPU}}}.$$
At $N_{\text{GPU}} = 1{,}024$ and $\text{MTBF}_1 = 1{,}000\text{ h}$, $\text{MTBF}_{\text{cluster}} \approx 58.6\text{ minutes}$! At $N_{\text{GPU}} = 4{,}096$, a node fails every **14.6 minutes**.

### 3.1 Young–Daly Optimal Checkpoint Cadence

Let $T_c$ be the checkpoint interval, $T_{\text{stall}}$ be the foreground training pause to persist a checkpoint, and $T_{\text{restart}}$ be cluster re-initialization + verified checkpoint restore time.

The **Effective Training Time Ratio (ETTR)**—the fraction of wall-clock cluster time performing productive forward/backward steps—is:
$$\text{ETTR}(T_c) = \frac{1 - T_{\text{stall}} / T_c}{1 + \left(\frac{1}{2} T_c + T_{\text{restart}}\right) / \text{MTBF}_{\text{cluster}}}.$$

Minimizing total wasted time $\frac{T_{\text{stall}}}{T_c} + \frac{T_c}{2\,\text{MTBF}_{\text{cluster}}}$ yields the **Young–Daly optimal checkpoint interval**:
$$T_c^* = \sqrt{2\, T_{\text{stall}}\, \text{MTBF}_{\text{cluster}}}.$$

**Key Systems Insight:**
- Synchronous disk checkpointing stalls all GPUs while hashing, serializing, writing, and `fsync()`-ing ($T_{\text{stall}} \sim 25\text{ s}$). Young–Daly forces infrequent checkpoints, causing large expected lost work ($\frac{1}{2} T_c^*$) on every crash.
- **Double-Buffered Asynchronous Checkpointing (`AsyncCheckpointer`)** reduces foreground stall to a fast host-RAM `memcpy` ($T_{\text{stall}} \ll 1\text{ s}$), shrinking $T_c^*$ by $\sqrt{T_{\text{sync}} / T_{\text{async}}}$ and lifting cluster ETTR dramatically at $1{,}024$–$4{,}096+$ GPUs—while offloading IEEE CRC32 + FIPS 180-4 SHA-256 Silent Data Corruption (SDC) checks and `fsync()` entirely to the background writer thread!

### 3.2 Silent Data Corruption (SDC) Detection Hierarchy

Bit flips in DRAM, PCIe transfers, or NVMe flash corrupt weights silently without raising OS I/O errors. `meshgrad`'s `MGCKPT01` binary shard format layers **three** independent integrity checks:
1. **Header IEEE CRC32:** Detects header tampering/truncation before allocating buffers; binds `(step, rank, meta_bytes, payload_bytes)` to prevent cross-rank or cross-step shard spoofing.
2. **Per-Tensor IEEE CRC32:** Pinpoints the exact tensor name affected by a 1-bit flip for rapid root-cause triage.
3. **Full-Shard IEEE CRC32 + FIPS 180-4 SHA-256:** Cryptographically guarantees bit-exact end-to-end payload integrity ($2^{-256}$ collision probability) prior to resuming training.

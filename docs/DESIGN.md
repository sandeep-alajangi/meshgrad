# `meshgrad` System Architecture & Engineering Design

This document details the internal architecture, memory layouts, synchronization invariants, wire formats, and adversarial hardening decisions behind `meshgrad`.

---

## 1. End-to-End Architecture

```mermaid
flowchart TB
    subgraph Py["Python 3D Parallelism Layer (Raw PyTorch Autograd, Zero torch.distributed)"]
        MESH["DeviceMesh3D\n(TP innermost × DP middle × PP outermost)"]
        FSDP["RawFSDPModel + ShardedAdamW\n(1/N_dp flat shards + ThreadPool prefetch)"]
        TP["Megatron Column/RowParallelLinear\n+ SequenceParallelRMSNorm"]
        PP["Pipeline1F1BEngine\n(Warmup → 1F1B Steady → Cooldown\n+ GPipe comparison mode)"]
        PYCKPT["AsyncCheckpointerPy\n(ctypes zero-overhead tensor bridge)"]
    end

    subgraph ABI["Stable C11 FFI Boundary (libminiccl_c.so / .dylib)"]
        CABI["miniccl_c.h\nThread-local error channel · Zero exceptions across FFI"]
    end

    subgraph CPP["C++20 Core Runtime (Zero External Dependencies)"]
        COLL["miniccl Collectives\nRing · Rabenseifner RHD · Binomial Tree\nReduceScatter · AllGather · Broadcast · MoE All-to-All(-v)"]
        SHM["RingArenaTransport\n128B-aligned Lock-Free SPSC Rings\n(InProcess Heap & POSIX shm_open + mmap)"]
        TCP["TcpMeshTransport\nFull-Duplex Non-Blocking Sockets + poll()\nMSG_NOSIGNAL / SO_NOSIGPIPE · Bounded Handshake"]
        CKPT["AsyncCheckpointer\n2-Slot Host-RAM Double Buffer\nBG Writer: Per-Tensor CRC32 + SHA-256 + fsync + Atomic Rename"]
        TRACE["TraceLogger\nAtomic origin_ns_ · Chrome/Perfetto JSON"]
    end

    MESH --> FSDP & TP & PP
    FSDP & TP & PP --> CABI
    PYCKPT --> CABI
    CABI --> COLL & CKPT
    COLL --> SHM & TCP
    CKPT --> TRACE
```

---

## 2. `miniccl` Transport & Arena Design

### 2.1 Lock-Free SPSC Arena Memory Layout (`shm_transport.cpp`)

Both `TransportKind::InProcess` (multi-threaded) and `TransportKind::PosixShm` (multi-process) share a single lock-free `RingArenaTransport` implementation over a flat contiguous arena:

```
+----------------------------------------------------------------------+
| ArenaHeader (128B aligned)                                           |
|   magic (atomic<u64>, release/acquire ready gate)                    |
|   world_size, num_slots, slot_bytes, channels_offset, data_offset    |
|   [128B] joined_count (atomic<u32>)                                  |
|   [128B] barrier_arrived (atomic<u32>)                               |
|   [128B] barrier_epoch (atomic<u64>)                                 |
+----------------------------------------------------------------------+
| SpscChannel[N * N]  (channel(src, dst) = src * N + dst)              |
|   [128B] head (atomic<u64> — producer-written, consumer-read)        |
|   [128B] tail (atomic<u64> — consumer-written, producer-read)        |
|   SlotMeta meta[2]  { bytes, tag, reserved }                         |
+----------------------------------------------------------------------+
| Slot Data Region: N * N * 2 * align_up(slot_bytes, 128)              |
+----------------------------------------------------------------------+
```

**Key Invariants:**
1. **False-Sharing Elimination (`kCacheLine = 128`):** Every hot atomic (`head`, `tail`, `barrier_arrived`, `barrier_epoch`, `joined_count`) sits on its own 128-byte boundary. On Intel Xeon x86_64, 128B alignment isolates both 64B L1 cache lines **and** the hardware adjacent-cache-line spatial prefetcher; on Apple Silicon arm64, it matches the native 128B L1/L2 line size.
2. **Release-Acquire Publication Protocol:**
   - Producer (`try_push_chunk`): verifies `seq - tail.load(acquire) < kNumSlots`, writes `meta[slot]` and `memcpy`s payload into `slot_data`, then publishes `head.store(seq + 1, release)`.
   - Consumer (`try_pop_chunk`): verifies `head.load(acquire) > seq`, checks `meta[slot].tag == expected_tag` and `chunk <= remaining`, copies payload out, then releases slot with `tail.store(seq + 1, release)`.
   - Because each `(src, dst)` pair has a dedicated SPSC channel, there are **zero locks** and **zero atomic RMWs** on the data path—only unidirectional load-acquire and store-release!
3. **Zero-Leak POSIX SHM Lifecycle:**
   - Rank 0 creates a short deterministic SHM name (`/mg_<16-hex-fnv1a>`, 20 chars $\le$ macOS `PSHMNAMLEN=31`) via `O_CREAT | O_EXCL | O_RDWR` and sizes it with `ftruncate()`.
   - Because POSIX guarantees fresh `ftruncate()` pages are zero-filled, Rank 0 writes non-atomic metadata fields without clobbering `hdr->magic` via non-atomic `memset`, then publishes `hdr->magic.store(kArenaReadyMagic, release)`. Joining ranks acquire `magic` and validate `hdr->world_size` and `hdr->slot_bytes` before incrementing `joined_count`.
   - Once all $N$ ranks synchronize at an initial barrier, Rank 0 immediately calls `shm_unlink()`. All ranks retain their live `mmap` references; if any rank is `SIGKILL`-ed mid-training, the kernel reclaims the shared memory automatically with **zero leaked `/dev/shm` artifacts**.
4. **Epoch-Reversing Sense Barrier:**
   - Every rank executes `barrier_arrived.fetch_add(1, acq_rel) + 1`. The $N$-th rank resets `barrier_arrived = 0` (`relaxed`) and publishes `barrier_epoch.store(next_epoch, release)`. Because all prior `fetch_add` RMWs synchronize into the $N$-th rank's `acq_rel`, and all waking ranks acquire `barrier_epoch == next_epoch` before starting the next epoch, barrier reuse is ABA-free and TSan-clean.

### 2.2 Full-Duplex TCP Mesh Transport (`TcpMeshTransport`)

- **Deadlock-Free Mesh Bootstrap:** Rank $r$ binds and listens on `base_port + r`, concurrently connects to all peers $p < r$ on a helper thread, and accepts peers $p > r$ via `poll()`-bounded `accept()` (20s timeout) with rank-ID handshake validation.
- **Signal Safety:** Passes `MSG_NOSIGNAL` (Linux) / `SO_NOSIGPIPE` (macOS) on all sockets so abrupt peer termination returns `EPIPE` cleanly as a C++ exception instead of killing the process with `SIGPIPE`.
- **Interleaved Full-Duplex `sendrecv`:** Uses `poll(POLLIN | POLLOUT)` on non-blocking `TCP_NODELAY` sockets with explicit `POLLERR | POLLNVAL` checks so simultaneous large bidirectional exchanges never stall on kernel socket buffers.

---

## 3. Collective Implementations & Sub-Communicator Splitting

- **`Communicator::split(color, key)`:** Executes an `AllGather` of `{color, key, rank}` tuples over the parent communicator, stably sorts peers sharing `color` by `(key, rank)`, increments a dedicated monotonic `split_seq_` counter (immune to `reset_stats()`), and constructs an isolated sub-transport (sub-arena, new POSIX SHM segment, or hashed ephemeral TCP port bucket in `[20000, 60000)`).
- **`DeviceMesh3D` Layout:** Maps global rank $r = p \cdot (D \cdot T) + d \cdot T + t$ into three orthogonal sub-communicators (`tp_pg` innermost, `dp_pg` middle, `pp_pg` outermost), keeping high-frequency TP traffic within the tightest locality domain.
- **In-Place Aliasing Safety:** `all_to_all` and `all_to_all_v` detect overlapping `send_buf` / `recv_buf` address ranges and stage the source buffer automatically so unread slices are never overwritten mid-exchange.

---

## 4. Zero-Stall Double-Buffered `AsyncCheckpointer`

### 4.1 Double-Buffer State Machine

```
Training Thread (Foreground)                 Background Writer Thread
────────────────────────────                 ────────────────────────
1. Wait for slot s in {0, 1} == Free
   Set slot[s].state = Writing
   (RAII rollback guard -> Free on throw)
2. Copy live tensors -> slot[s].payload
   (NO mutex held; NO hashing; NO I/O!)
3. Under mu_: slot[s].state = Ready          4. Pop slot s from ready_queue_
   Push s -> ready_queue_, notify_one()         Set slot[s].state = Writing
   Return immediately to Step t+1!           5. Compute per-tensor CRC32,
                                                shard CRC32, FIPS 180-4 SHA-256
                                             6. Write MGCKPT01 to step_X_rR.tmp/
                                                fsync(fd) [checked!]
                                             7. rename(tmp_shard -> step_X/rank_R)
                                                write_file_atomic(manifest_rank_R.json)
                                                write_file_atomic(latest.json) [rank 0]
                                                fsync(step_X dir)
                                             8. Under mu_: slot[s].state = Free
                                                notify_all()
```

### 4.2 Binary Shard Format (`MGCKPT01`)

| Section | Size | Contents |
| :--- | :--- | :--- |
| `ShardFileHeader` | 96 bytes | `magic[8]="MGCKPT01"`, `version=1`, `rank`, `step`, `num_tensors`, `meta_bytes`, `payload_bytes`, `payload_crc32`, `header_crc32`, `payload_sha256[32]` |
| Metadata Table | `meta_bytes` | Length-prefixed `(name, dtype, ndim, shape[], offset, num_bytes, tensor_crc32)` per tensor |
| Tensor Payload | `payload_bytes` | Contiguous raw bytes of all tensors in deterministic sorted order |

**Crash-Safety & Adversarial Verification Guarantees (`load_and_verify`):**
- Never touches a committed `step_XXXXXXXX` directory until the full shard is written and `fsync`-ed inside `step_XXXXXXXX_rR.tmp/`.
- Verifies `header_crc32`, `hdr.step == step`, `hdr.rank == rank`, exact on-disk `file_size == sizeof(hdr) + meta_bytes + payload_bytes`, `ndim <= 64`, overflow-safe tensor bounds (`offset <= payload.size() && num_bytes <= payload.size() - offset`), per-tensor CRC32, full-shard CRC32, and full-shard SHA-256.
- Multi-rank recovery (`find_latest_committed_step(root, out_step, expected_world_size)`) verifies all ranks `[0, expected_world_size)` committed their manifests, automatically rolling back past partial multi-rank steps after a mid-checkpoint `SIGKILL`.

---

## 5. Independent Adversarial Review & Hardening Log

During our adversarial audit of the C++20 and Python layers, we identified and fixed the following P0/P1 defects (each backed by dedicated ASan/TSan/pytest regression tests):

| ID | Severity | Component | Defect Found | Fix & Regression Test |
| :--- | :---: | :--- | :--- | :--- |
| **A1** | **P0** | `trace_logger.hpp` | TSan data race: `now_us()` read `origin_` without lock while `clear()` mutated it under `mu_`; `escape_json` missed control chars (`\n`, `\t`, `\r`). | Converted `origin_ns_` to `std::atomic<int64_t>` and escaped all ASCII `< 0x20`. Verified under TSan with concurrent reader/clearer stress test. |
| **A2** | **P0** | `async_checkpointer.cpp` | Exception during host-RAM staging in `save_async()` left `HostSlot::State::Writing` stuck forever, deadlocking `wait_all()` and destructor. | Added `SlotRollbackGuard` RAII rollback + upfront null-pointer and payload-overflow validation. |
| **A3** | **P0** | `async_checkpointer.cpp` | `load_and_verify()` did not validate `hdr.step`/`hdr.rank` (allowing cross-rank shard spoofing), checked `offset + num_bytes` with wrap-around overflow risk, and allocated `meta_bytes`/`payload_bytes` before verifying on-disk file size. | Added exact file-size validation, identity check (`hdr.step`, `hdr.rank`), overflow-safe bounds checks, `ndim <= 64`, trailing-byte rejection, and checked `::fsync(fd)`. |
| **A4** | **P0** | `shm_transport.cpp` | Rank 0 called non-atomic `memset`/placement-new on `ArenaHeader::magic` after `ftruncate` while joining ranks could already be polling `magic.load(acquire)`; missing overflow checks in `compute_arena_layout`; missing `MSG_NOSIGNAL` in Linux TCP `send()`. | Leveraged POSIX zero-filled `O_CREAT\|O_EXCL`+`ftruncate` for race-free SHM init + peer metadata validation; added checked arithmetic; added `MSG_NOSIGNAL`/`SO_NOSIGPIPE`, FD-leak cleanup, and `poll()`-bounded `accept()`. |
| **A5** | **P0** | `collectives.cpp` | `Communicator::split()` derived `split_seq` from `stats_.collective_calls` (colliding after `reset_stats()`); in-place `all_to_all` (`send_buf == recv_buf`) corrupted unread peer slices; `all_to_all_v` risked `nullptr + offset` UBSan error when count == 0. | Added monotonic `split_seq_` member; added overlap detection + staging in `all_to_all`/`all_to_all_v`; guarded zero-count pointer arithmetic. |
| **A6** | **P0** | `pipeline_parallel.py` | `TAG_FWD = 101`, `TAG_BWD = 202` collided whenever `num_microbatches >= 101` (`101 + 101 == 202`). | Moved to disjoint high-bit namespaces (`0x10000000` / `0x20000000`) and added GPipe comparison schedule. |
| **A7** | **P1** | `comm.py`, `fsdp.py`, `tensor_parallel.py`, `checkpoint.py` | Linux Python could accidentally `dlopen()` ASan/TSan `.so`; missing CPU-tensor and SP sequence-divisibility checks; `RawFSDPModel.forward()` could abandon an in-flight prefetch future on exception. | Platform-aware `.so`/`.dylib` resolution avoiding sanitizer auto-load on Linux; strict CPU/shape/divisibility guards; `try/finally` prefetch draining + context manager cleanup. |

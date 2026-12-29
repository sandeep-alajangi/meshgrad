"""ctypes bridge to C++20 libminiccl_c (POSIX SHM / TCP) and 3D DeviceMesh."""

from __future__ import annotations

import ctypes
import enum
import os
import sys
from pathlib import Path
from typing import Optional

import torch


class ReduceOp(enum.IntEnum):
    SUM = 0
    AVG = 1
    MAX = 2
    MIN = 3


class AllReduceAlgo(enum.IntEnum):
    AUTO = 0
    RING = 1
    RABENSEIFNER = 2
    TREE = 3


_LIB: Optional[ctypes.CDLL] = None


def load_miniccl_lib() -> ctypes.CDLL:
    """Locate and load libminiccl_c shared library with strict C prototypes."""
    global _LIB
    if _LIB is not None:
        return _LIB

    env_path = os.environ.get("MESHGRAD_LIB_PATH")
    repo_root = Path(__file__).resolve().parents[2]
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    exts = ("dylib", "so") if sys.platform == "darwin" else ("so", "dylib")
    for ext in exts:
        candidates.extend(
            [
                repo_root / "build" / "release-native" / f"libminiccl_c.{ext}",
                repo_root / "build" / f"libminiccl_c.{ext}",
            ]
        )
        # Only fall back to sanitizer builds on macOS or when explicitly requested via env,
        # because dlopen()-ing libasan/libtsan .so into a non-sanitized Linux Python aborts.
        if sys.platform == "darwin":
            candidates.extend(
                [
                    repo_root / "build" / "debug-asan" / f"libminiccl_c.{ext}",
                    repo_root / "build" / "debug-tsan" / f"libminiccl_c.{ext}",
                ]
            )

    lib_path = None
    for cand in candidates:
        if cand.exists():
            lib_path = cand
            break
    if lib_path is None:
        raise FileNotFoundError(
            "Could not locate libminiccl_c shared library. Build with: "
            "`cmake --preset release-native && cmake --build --preset release-native`."
        )

    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_uint16 = ctypes.c_uint16
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_size_t = ctypes.c_size_t
    c_char_p = ctypes.c_char_p
    c_double_p = ctypes.POINTER(ctypes.c_double)

    lib.meshgrad_comm_create_shm.argtypes = [c_int, c_int, c_char_p, c_size_t]
    lib.meshgrad_comm_create_shm.restype = c_void_p

    lib.meshgrad_comm_create_tcp.argtypes = [c_int, c_int, c_char_p, c_uint16]
    lib.meshgrad_comm_create_tcp.restype = c_void_p

    lib.meshgrad_comm_split.argtypes = [c_void_p, c_int, c_int]
    lib.meshgrad_comm_split.restype = c_void_p

    lib.meshgrad_comm_destroy.argtypes = [c_void_p]
    lib.meshgrad_comm_destroy.restype = None

    lib.meshgrad_comm_rank.argtypes = [c_void_p]
    lib.meshgrad_comm_rank.restype = c_int

    lib.meshgrad_comm_world_size.argtypes = [c_void_p]
    lib.meshgrad_comm_world_size.restype = c_int

    lib.meshgrad_barrier.argtypes = [c_void_p]
    lib.meshgrad_barrier.restype = c_int

    lib.meshgrad_send.argtypes = [c_void_p, c_void_p, c_size_t, c_int, c_uint32]
    lib.meshgrad_send.restype = c_int

    lib.meshgrad_recv.argtypes = [c_void_p, c_void_p, c_size_t, c_int, c_uint32]
    lib.meshgrad_recv.restype = c_int

    lib.meshgrad_sendrecv.argtypes = [
        c_void_p,
        c_void_p,
        c_size_t,
        c_int,
        c_void_p,
        c_size_t,
        c_int,
        c_uint32,
    ]
    lib.meshgrad_sendrecv.restype = c_int

    lib.meshgrad_broadcast.argtypes = [c_void_p, c_void_p, c_size_t, c_int]
    lib.meshgrad_broadcast.restype = c_int

    lib.meshgrad_all_reduce_f32.argtypes = [c_void_p, c_void_p, c_size_t, c_int, c_int]
    lib.meshgrad_all_reduce_f32.restype = c_int

    lib.meshgrad_all_reduce_f64.argtypes = [c_void_p, c_void_p, c_size_t, c_int, c_int]
    lib.meshgrad_all_reduce_f64.restype = c_int

    lib.meshgrad_reduce_scatter_f32.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_size_t,
        c_int,
        c_int,
    ]
    lib.meshgrad_reduce_scatter_f32.restype = c_int

    lib.meshgrad_all_gather.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t, c_int]
    lib.meshgrad_all_gather.restype = c_int

    lib.meshgrad_all_to_all.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t]
    lib.meshgrad_all_to_all.restype = c_int

    lib.meshgrad_unlink_shm.argtypes = [c_char_p]
    lib.meshgrad_unlink_shm.restype = None

    lib.meshgrad_last_error.argtypes = []
    lib.meshgrad_last_error.restype = c_char_p

    # Checkpointer C ABI
    lib.meshgrad_ckpt_create.argtypes = [c_char_p, c_int]
    lib.meshgrad_ckpt_create.restype = c_void_p

    lib.meshgrad_ckpt_destroy.argtypes = [c_void_p]
    lib.meshgrad_ckpt_destroy.restype = None

    lib.meshgrad_ckpt_save_async.argtypes = [
        c_void_p,
        c_uint64,
        c_int,
        c_size_t,
        ctypes.POINTER(c_char_p),
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(c_size_t),
        c_double_p,
    ]
    lib.meshgrad_ckpt_save_async.restype = c_int

    lib.meshgrad_ckpt_wait_all.argtypes = [c_void_p]
    lib.meshgrad_ckpt_wait_all.restype = c_int

    lib.meshgrad_ckpt_load_verify.argtypes = [
        c_char_p,
        c_uint64,
        c_int,
        c_size_t,
        ctypes.POINTER(c_char_p),
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(c_size_t),
    ]
    lib.meshgrad_ckpt_load_verify.restype = c_int

    lib.meshgrad_ckpt_find_latest.argtypes = [c_char_p, ctypes.POINTER(c_uint64)]
    lib.meshgrad_ckpt_find_latest.restype = c_int

    lib.meshgrad_crc32.argtypes = [c_void_p, c_size_t]
    lib.meshgrad_crc32.restype = c_uint32

    _LIB = lib
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    msg = lib.meshgrad_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown miniccl error"


def unlink_shm(rendezvous_id: str) -> None:
    lib = load_miniccl_lib()
    lib.meshgrad_unlink_shm(rendezvous_id.encode("utf-8"))


class ProcessGroup:
    """Zero-wrapper collective process group backed directly by C++ miniccl."""

    def __init__(self, handle: int, lib: Optional[ctypes.CDLL] = None):
        self._lib = lib or load_miniccl_lib()
        self._handle = ctypes.c_void_p(handle)
        self.rank: int = int(self._lib.meshgrad_comm_rank(self._handle))
        self.world_size: int = int(self._lib.meshgrad_comm_world_size(self._handle))

    @classmethod
    def create_shm(
        cls,
        rank: int,
        world_size: int,
        rendezvous_id: str,
        slot_bytes: int = 512 * 1024,
    ) -> "ProcessGroup":
        lib = load_miniccl_lib()
        handle = lib.meshgrad_comm_create_shm(
            rank, world_size, rendezvous_id.encode("utf-8"), slot_bytes
        )
        if not handle:
            raise RuntimeError(f"meshgrad_comm_create_shm failed: {_last_error(lib)}")
        return cls(handle, lib)

    @classmethod
    def create_tcp(
        cls,
        rank: int,
        world_size: int,
        host: str = "127.0.0.1",
        base_port: int = 29500,
    ) -> "ProcessGroup":
        lib = load_miniccl_lib()
        handle = lib.meshgrad_comm_create_tcp(
            rank, world_size, host.encode("utf-8"), base_port
        )
        if not handle:
            raise RuntimeError(f"meshgrad_comm_create_tcp failed: {_last_error(lib)}")
        return cls(handle, lib)

    def split(self, color: int, key: int = 0) -> "ProcessGroup":
        handle = self._lib.meshgrad_comm_split(self._handle, int(color), int(key))
        if not handle:
            raise RuntimeError(f"meshgrad_comm_split failed: {_last_error(self._lib)}")
        return ProcessGroup(handle, self._lib)

    def close(self) -> None:
        if self._handle and self._handle.value:
            self._lib.meshgrad_comm_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_open(self) -> None:
        if not self._handle or not self._handle.value:
            raise RuntimeError("ProcessGroup is closed")

    @staticmethod
    def _require_cpu(tensor: torch.Tensor, op: str) -> None:
        if not tensor.is_cpu:
            raise ValueError(f"miniccl {op} requires CPU tensors (got device={tensor.device})")

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"miniccl {op} failed (rc={rc}): {_last_error(self._lib)}")

    def barrier(self) -> None:
        self._require_open()
        if self.world_size <= 1:
            return
        self._check(self._lib.meshgrad_barrier(self._handle), "barrier")

    def send(self, tensor: torch.Tensor, dst: int, tag: int = 0) -> None:
        self._require_open()
        self._require_cpu(tensor, "send")
        t = tensor.detach().contiguous()
        nbytes = t.numel() * t.element_size()
        self._check(
            self._lib.meshgrad_send(
                self._handle, ctypes.c_void_p(t.data_ptr()), nbytes, int(dst), int(tag)
            ),
            "send",
        )

    def recv(self, tensor: torch.Tensor, src: int, tag: int = 0) -> torch.Tensor:
        self._require_open()
        self._require_cpu(tensor, "recv")
        if not tensor.is_contiguous():
            raise ValueError("recv destination tensor must be contiguous")
        nbytes = tensor.numel() * tensor.element_size()
        self._check(
            self._lib.meshgrad_recv(
                self._handle, ctypes.c_void_p(tensor.data_ptr()), nbytes, int(src), int(tag)
            ),
            "recv",
        )
        return tensor

    def sendrecv(
        self,
        send_tensor: torch.Tensor,
        dst: int,
        recv_tensor: torch.Tensor,
        src: int,
        tag: int = 0,
    ) -> torch.Tensor:
        self._require_open()
        self._require_cpu(send_tensor, "sendrecv")
        self._require_cpu(recv_tensor, "sendrecv")
        s = send_tensor.detach().contiguous()
        if not recv_tensor.is_contiguous():
            raise ValueError("sendrecv destination tensor must be contiguous")
        self._check(
            self._lib.meshgrad_sendrecv(
                self._handle,
                ctypes.c_void_p(s.data_ptr()),
                s.numel() * s.element_size(),
                int(dst),
                ctypes.c_void_p(recv_tensor.data_ptr()),
                recv_tensor.numel() * recv_tensor.element_size(),
                int(src),
                int(tag),
            ),
            "sendrecv",
        )
        return recv_tensor

    def broadcast(self, tensor: torch.Tensor, root: int = 0) -> torch.Tensor:
        self._require_open()
        self._require_cpu(tensor, "broadcast")
        if self.world_size <= 1:
            return tensor
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        nbytes = t.numel() * t.element_size()
        self._check(
            self._lib.meshgrad_broadcast(
                self._handle, ctypes.c_void_p(t.data_ptr()), nbytes, int(root)
            ),
            "broadcast",
        )
        if t is not tensor:
            tensor.copy_(t)
        return tensor

    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        algo: AllReduceAlgo = AllReduceAlgo.AUTO,
    ) -> torch.Tensor:
        self._require_open()
        self._require_cpu(tensor, "all_reduce")
        if self.world_size <= 1 or tensor.numel() == 0:
            return tensor
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        if t.dtype == torch.float32:
            rc = self._lib.meshgrad_all_reduce_f32(
                self._handle, ctypes.c_void_p(t.data_ptr()), t.numel(), int(op), int(algo)
            )
        elif t.dtype == torch.float64:
            rc = self._lib.meshgrad_all_reduce_f64(
                self._handle, ctypes.c_void_p(t.data_ptr()), t.numel(), int(op), int(algo)
            )
        else:
            f32 = t.to(torch.float32).contiguous()
            rc = self._lib.meshgrad_all_reduce_f32(
                self._handle, ctypes.c_void_p(f32.data_ptr()), f32.numel(), int(op), int(algo)
            )
            self._check(rc, "all_reduce")
            tensor.copy_(f32.to(tensor.dtype))
            return tensor
        self._check(rc, "all_reduce")
        if t is not tensor:
            tensor.copy_(t)
        return tensor

    def reduce_scatter(
        self,
        send_tensor: torch.Tensor,
        recv_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        algo: AllReduceAlgo = AllReduceAlgo.RING,
    ) -> torch.Tensor:
        self._require_open()
        self._require_cpu(send_tensor, "reduce_scatter")
        self._require_cpu(recv_tensor, "reduce_scatter")
        s = send_tensor.detach().contiguous()
        if not recv_tensor.is_contiguous():
            raise ValueError("reduce_scatter recv_tensor must be contiguous")
        if s.numel() != recv_tensor.numel() * self.world_size:
            raise ValueError(
                f"reduce_scatter shape mismatch: send={s.numel()} vs "
                f"world_size*recv={self.world_size * recv_tensor.numel()}"
            )
        if self.world_size <= 1:
            recv_tensor.copy_(s.view_as(recv_tensor))
            return recv_tensor
        if s.dtype != torch.float32 or recv_tensor.dtype != torch.float32:
            raise TypeError("reduce_scatter expects float32 tensors")
        self._check(
            self._lib.meshgrad_reduce_scatter_f32(
                self._handle,
                ctypes.c_void_p(s.data_ptr()),
                ctypes.c_void_p(recv_tensor.data_ptr()),
                recv_tensor.numel(),
                int(op),
                int(algo),
            ),
            "reduce_scatter",
        )
        return recv_tensor

    def all_gather(
        self,
        send_tensor: torch.Tensor,
        recv_tensor: torch.Tensor,
        algo: AllReduceAlgo = AllReduceAlgo.RING,
    ) -> torch.Tensor:
        self._require_open()
        self._require_cpu(send_tensor, "all_gather")
        self._require_cpu(recv_tensor, "all_gather")
        s = send_tensor.detach().contiguous()
        if not recv_tensor.is_contiguous():
            raise ValueError("all_gather recv_tensor must be contiguous")
        send_bytes = s.numel() * s.element_size()
        recv_bytes = recv_tensor.numel() * recv_tensor.element_size()
        if recv_bytes != send_bytes * self.world_size:
            raise ValueError(
                f"all_gather byte mismatch: recv={recv_bytes} vs world*send={send_bytes * self.world_size}"
            )
        if self.world_size <= 1:
            recv_tensor.copy_(s.view_as(recv_tensor))
            return recv_tensor
        self._check(
            self._lib.meshgrad_all_gather(
                self._handle,
                ctypes.c_void_p(s.data_ptr()),
                ctypes.c_void_p(recv_tensor.data_ptr()),
                send_bytes,
                int(algo),
            ),
            "all_gather",
        )
        return recv_tensor

    def all_to_all(
        self, send_tensor: torch.Tensor, recv_tensor: torch.Tensor
    ) -> torch.Tensor:
        self._require_open()
        self._require_cpu(send_tensor, "all_to_all")
        self._require_cpu(recv_tensor, "all_to_all")
        s = send_tensor.detach().contiguous()
        if not recv_tensor.is_contiguous():
            raise ValueError("all_to_all recv_tensor must be contiguous")
        total_bytes = s.numel() * s.element_size()
        recv_bytes = recv_tensor.numel() * recv_tensor.element_size()
        if total_bytes != recv_bytes:
            raise ValueError(
                f"all_to_all byte mismatch: send={total_bytes} vs recv={recv_bytes}"
            )
        if total_bytes % self.world_size != 0:
            raise ValueError(
                f"all_to_all total_bytes ({total_bytes}) must be divisible by world_size ({self.world_size})"
            )
        per_peer = total_bytes // self.world_size
        self._check(
            self._lib.meshgrad_all_to_all(
                self._handle,
                ctypes.c_void_p(s.data_ptr()),
                ctypes.c_void_p(recv_tensor.data_ptr()),
                per_peer,
            ),
            "all_to_all",
        )
        return recv_tensor


class DeviceMesh3D:
    """
    3D parallelism device mesh over C++ miniccl sub-communicators.

    Rank coordinate layout (TP innermost -> DP middle -> PP outermost):
      global_rank = pp_rank * (dp_size * tp_size) + dp_rank * tp_size + tp_rank
    """

    def __init__(
        self,
        world_pg: ProcessGroup,
        dp_size: int = 1,
        tp_size: int = 1,
        pp_size: int = 1,
    ):
        if dp_size * tp_size * pp_size != world_pg.world_size:
            raise ValueError(
                f"Mesh dims ({dp_size}x{tp_size}x{pp_size}) != world_size ({world_pg.world_size})"
            )
        self.world_pg = world_pg
        self.dp_size = dp_size
        self.tp_size = tp_size
        self.pp_size = pp_size

        r = world_pg.rank
        self.tp_rank = r % tp_size
        self.dp_rank = (r // tp_size) % dp_size
        self.pp_rank = r // (tp_size * dp_size)

        # TP group: same (pp_rank, dp_rank), ordered by tp_rank
        tp_color = self.pp_rank * dp_size + self.dp_rank
        self.tp_pg = world_pg.split(tp_color, self.tp_rank)

        # DP group: same (pp_rank, tp_rank), ordered by dp_rank
        dp_color = self.pp_rank * tp_size + self.tp_rank
        self.dp_pg = world_pg.split(dp_color, self.dp_rank)

        # PP group: same (dp_rank, tp_rank), ordered by pp_rank
        pp_color = self.dp_rank * tp_size + self.tp_rank
        self.pp_pg = world_pg.split(pp_color, self.pp_rank)

    def close(self) -> None:
        self.pp_pg.close()
        self.dp_pg.close()
        self.tp_pg.close()

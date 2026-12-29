"""Python wrapper over C++ double-buffered AsyncCheckpointer with CRC32/SHA-256 SDC verification."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, Optional

import torch

from .comm import _last_error, load_miniccl_lib


class AsyncCheckpointerPy:
    """Zero-stall double-buffered async checkpointer backed by C++ AsyncCheckpointer."""

    def __init__(self, root_dir: str | Path, fsync_enabled: bool = True):
        self._lib = load_miniccl_lib()
        self.root_dir = Path(root_dir)
        self._handle = ctypes.c_void_p(
            self._lib.meshgrad_ckpt_create(str(self.root_dir).encode("utf-8"), int(fsync_enabled))
        )
        if not self._handle.value:
            raise RuntimeError(f"meshgrad_ckpt_create failed: {_last_error(self._lib)}")

    def close(self) -> None:
        if self._handle and self._handle.value:
            self._lib.meshgrad_ckpt_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_open(self) -> None:
        if not self._handle or not self._handle.value:
            raise RuntimeError("AsyncCheckpointerPy is closed")

    def save_async(
        self, step: int, rank: int, state_dict: Dict[str, torch.Tensor]
    ) -> float:
        """Snapshot PyTorch tensors into C++ host-RAM double buffer; returns stall_ms."""
        self._require_open()
        items = [(k, v.detach().cpu().contiguous()) for k, v in sorted(state_dict.items())]
        n = len(items)
        names_arr = (ctypes.c_char_p * n)(*[k.encode("utf-8") for k, _ in items])
        ptrs_arr = (ctypes.c_void_p * n)(*[ctypes.c_void_p(t.data_ptr()) for _, t in items])
        bytes_arr = (ctypes.c_size_t * n)(*[t.numel() * t.element_size() for _, t in items])
        stall_ms = ctypes.c_double(0.0)

        rc = self._lib.meshgrad_ckpt_save_async(
            self._handle,
            ctypes.c_uint64(step),
            ctypes.c_int(rank),
            ctypes.c_size_t(n),
            names_arr,
            ptrs_arr,
            bytes_arr,
            ctypes.byref(stall_ms),
        )
        if rc != 0:
            raise RuntimeError(f"meshgrad_ckpt_save_async failed: {_last_error(self._lib)}")
        return float(stall_ms.value)

    def wait_all(self) -> None:
        self._require_open()
        rc = self._lib.meshgrad_ckpt_wait_all(self._handle)
        if rc != 0:
            raise RuntimeError(f"meshgrad_ckpt_wait_all failed: {_last_error(self._lib)}")

    @staticmethod
    def find_latest_step(root_dir: str | Path) -> Optional[int]:
        lib = load_miniccl_lib()
        out_step = ctypes.c_uint64(0)
        rc = lib.meshgrad_ckpt_find_latest(
            str(root_dir).encode("utf-8"), ctypes.byref(out_step)
        )
        if rc < 0:
            raise RuntimeError(f"meshgrad_ckpt_find_latest failed: {_last_error(lib)}")
        return int(out_step.value) if rc == 1 else None

    @staticmethod
    def load_and_verify_into(
        root_dir: str | Path,
        step: int,
        rank: int,
        target_state_dict: Dict[str, torch.Tensor],
    ) -> None:
        """Verify CRC32+SHA-256 on disk and restore bytes directly into target tensors."""
        lib = load_miniccl_lib()
        items = [(k, v) for k, v in sorted(target_state_dict.items())]
        n = len(items)
        # Ensure contiguous CPU staging buffers for direct C++ memcpy
        buffers = [
            t if (t.is_cpu and t.is_contiguous()) else t.detach().cpu().contiguous()
            for _, t in items
        ]
        names_arr = (ctypes.c_char_p * n)(*[k.encode("utf-8") for k, _ in items])
        ptrs_arr = (ctypes.c_void_p * n)(*[ctypes.c_void_p(b.data_ptr()) for b in buffers])
        bytes_arr = (ctypes.c_size_t * n)(*[b.numel() * b.element_size() for b in buffers])

        rc = lib.meshgrad_ckpt_load_verify(
            str(root_dir).encode("utf-8"),
            ctypes.c_uint64(step),
            ctypes.c_int(rank),
            ctypes.c_size_t(n),
            names_arr,
            ptrs_arr,
            bytes_arr,
        )
        if rc != 0:
            raise RuntimeError(f"Checkpoint verification/load failed: {_last_error(lib)}")
        with torch.no_grad():
            for (_, orig), buf in zip(items, buffers):
                if buf is not orig:
                    orig.copy_(buf.to(device=orig.device))

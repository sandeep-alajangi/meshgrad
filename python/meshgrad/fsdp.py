"""Raw ZeRO-2 / FSDP parameter, gradient, and optimizer sharding over C++ miniccl."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.func import functional_call

from .comm import AllReduceAlgo, ProcessGroup, ReduceOp


class _FSDPAllGatherFn(torch.autograd.Function):
    """
    First-principles FSDP autograd primitive over C++ miniccl:
      Forward:  AllGather(param_shard) -> full_flat_param (consumes optional prefetched buffer)
      Backward: ReduceScatter(grad_full_flat, op=Avg) -> grad_shard (exact 1/N_dp global avg!)
    """

    @staticmethod
    def forward(
        ctx,
        param_shard: torch.Tensor,
        dp_pg: ProcessGroup,
        prefetched: Optional[torch.Tensor],
    ) -> torch.Tensor:
        ctx.dp_pg = dp_pg
        ctx.shard_len = param_shard.numel()
        if dp_pg.world_size <= 1:
            return param_shard
        if prefetched is not None:
            return prefetched
        full = torch.empty(
            param_shard.numel() * dp_pg.world_size,
            dtype=param_shard.dtype,
            device=param_shard.device,
        )
        dp_pg.all_gather(param_shard, full, AllReduceAlgo.RING)
        return full

    @staticmethod
    def backward(ctx, grad_full: torch.Tensor):
        dp_pg: ProcessGroup = ctx.dp_pg
        if dp_pg.world_size <= 1:
            return grad_full, None, None
        grad_shard = torch.empty(
            ctx.shard_len, dtype=grad_full.dtype, device=grad_full.device
        )
        dp_pg.reduce_scatter(
            grad_full.contiguous(), grad_shard, ReduceOp.AVG, AllReduceAlgo.RING
        )
        return grad_shard, None, None


@dataclass
class _ParamSpec:
    name: str
    shape: Tuple[int, ...]
    offset: int
    numel: int


class FSDPUnit(nn.Module):
    """
    Shards a single module's parameters across `dp_pg` into a 1/N_dp flat shard.

    Memory per rank:
      - Permanent weights:  1/N_dp of unit params
      - Permanent grads:    1/N_dp of unit grads
      - AdamW m, v states:  1/N_dp of unit optimizer states (total 16*Psi/N_dp bytes!)
    """

    def __init__(self, module: nn.Module, dp_pg: ProcessGroup):
        super().__init__()
        self.dp_pg = dp_pg
        self._template_module = module
        self._specs: List[_ParamSpec] = []
        self._buffers_dict: Dict[str, torch.Tensor] = dict(module.named_buffers())

        flat_chunks: List[torch.Tensor] = []
        offset = 0
        for name, p in module.named_parameters():
            n = p.numel()
            self._specs.append(_ParamSpec(name=name, shape=tuple(p.shape), offset=offset, numel=n))
            flat_chunks.append(p.detach().reshape(-1).to(torch.float32))
            offset += n

        self.raw_numel = offset
        dp = dp_pg.world_size
        self.shard_numel = (self.raw_numel + dp - 1) // dp if self.raw_numel > 0 else 0
        self.padded_numel = self.shard_numel * dp

        full_flat = torch.zeros(self.padded_numel, dtype=torch.float32)
        if flat_chunks:
            full_flat[: self.raw_numel].copy_(torch.cat(flat_chunks))

        lo = dp_pg.rank * self.shard_numel
        hi = lo + self.shard_numel
        # ONLY this rank's 1/N_dp parameter shard is kept as an active nn.Parameter!
        self.param_shard = nn.Parameter(full_flat[lo:hi].clone())

        # Strip template parameters to empty placeholders so unsharded weights consume ~0 RAM!
        for p in self._template_module.parameters():
            p.requires_grad_(False)
            p.data = torch.empty(0, dtype=p.dtype)

    def prefetch_all_gather(self) -> torch.Tensor:
        """Execute AllGather into a fresh flat buffer (safe to run on a prefetch thread)."""
        if self.dp_pg.world_size <= 1:
            return self.param_shard.detach()
        full = torch.empty(self.padded_numel, dtype=torch.float32)
        self.dp_pg.all_gather(self.param_shard.detach(), full, AllReduceAlgo.RING)
        return full

    def reconstruct_params(self, full_flat: torch.Tensor) -> Dict[str, torch.Tensor]:
        params_and_buffers: Dict[str, torch.Tensor] = dict(self._buffers_dict)
        for spec in self._specs:
            params_and_buffers[spec.name] = full_flat[spec.offset : spec.offset + spec.numel].view(
                spec.shape
            )
        return params_and_buffers

    def forward(
        self, *args: Any, prefetched_flat: Optional[torch.Tensor] = None, **kwargs: Any
    ) -> Any:
        full_flat = _FSDPAllGatherFn.apply(self.param_shard, self.dp_pg, prefetched_flat)
        params_dict = self.reconstruct_params(full_flat)
        return functional_call(self._template_module, params_dict, args, kwargs)

    def gather_full_state_dict(self) -> Dict[str, torch.Tensor]:
        """Materialize unsharded state dict (for parity checks / evaluation)."""
        with torch.no_grad():
            full_flat = self.prefetch_all_gather()
            return {
                spec.name: full_flat[spec.offset : spec.offset + spec.numel]
                .view(spec.shape)
                .clone()
                for spec in self._specs
            }


class RawFSDPModel(nn.Module):
    """
    Wraps a MiniGPT model into per-block FSDP units with pipelined forward AllGather prefetch
    and automatic backward ReduceScatter over C++ miniccl (ZERO torch.distributed.fsdp!).
    """

    def __init__(
        self,
        model: nn.Module,
        dp_pg: ProcessGroup,
        prefetch_overlap: bool = True,
    ):
        super().__init__()
        self.dp_pg = dp_pg
        self.prefetch_overlap = prefetch_overlap and (dp_pg.world_size > 1)
        self._prefetch_pool = (
            ThreadPoolExecutor(max_workers=1) if self.prefetch_overlap else None
        )

        # Shard embedding, each transformer block independently, and final norm + lm_head
        self.embed_unit = FSDPUnit(model.tok_emb, dp_pg)
        self.block_units = nn.ModuleList([FSDPUnit(blk, dp_pg) for blk in model.blocks])
        self.head_module = nn.Sequential(model.ln_f, model.lm_head)
        self.head_unit = FSDPUnit(self.head_module, dp_pg)
        self._seq_parallel = getattr(model, "sequence_parallel", False)
        self._tp_pg = getattr(model, "tp_pg", None)
        self.config = model.config

    def close(self) -> None:
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=True)
            self._prefetch_pool = None

    def __enter__(self) -> "RawFSDPModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def shard_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def full_param_count(self) -> int:
        total = self.embed_unit.raw_numel + self.head_unit.raw_numel
        for bu in self.block_units:
            total += bu.raw_numel
        return total

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, S] -> sequence-first [S, B, H]
        x = self.embed_unit(input_ids).transpose(0, 1).contiguous()
        if self._seq_parallel and self._tp_pg is not None and self._tp_pg.world_size > 1:
            from .tensor_parallel import scatter_to_sequence_parallel

            x = scatter_to_sequence_parallel(x, self._tp_pg)

        n_blocks = len(self.block_units)
        next_fut: Optional[Future] = None
        try:
            if self.prefetch_overlap and self._prefetch_pool is not None and n_blocks > 0:
                next_fut = self._prefetch_pool.submit(self.block_units[0].prefetch_all_gather)

            for i, unit in enumerate(self.block_units):
                prefetched = next_fut.result() if next_fut is not None else None
                next_fut = None
                # Kick off AllGather for block i+1 (or head_unit) in parallel with block i compute!
                if self.prefetch_overlap and self._prefetch_pool is not None:
                    if i + 1 < n_blocks:
                        next_fut = self._prefetch_pool.submit(
                            self.block_units[i + 1].prefetch_all_gather
                        )
                    else:
                        next_fut = self._prefetch_pool.submit(self.head_unit.prefetch_all_gather)
                x = unit(x, prefetched_flat=prefetched)

            prefetched_head = next_fut.result() if next_fut is not None else None
            next_fut = None
        finally:
            if next_fut is not None:
                try:
                    next_fut.result()
                except Exception:
                    pass

        if self._seq_parallel and self._tp_pg is not None and self._tp_pg.world_size > 1:
            from .tensor_parallel import gather_from_sequence_parallel

            x = gather_from_sequence_parallel(x, self._tp_pg)
        logits = self.head_unit(x, prefetched_flat=prefetched_head)  # [S, B, V]
        return logits.transpose(0, 1).contiguous()  # [B, S, V]


class ShardedAdamW:
    """
    Clean-room sharded AdamW optimizer storing m & v strictly on each rank's 1/N_dp shards.
    Matches torch.optim.AdamW(lr, betas, eps, weight_decay) numerically (< 1e-6).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay != 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = (v.sqrt() / (bc2**0.5)).add_(self.eps)
            step_size = self.lr / bc1
            p.addcdiv_(m, denom, value=-step_size)

    def state_tensors(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for idx, (m, v) in enumerate(zip(self.m, self.v)):
            out[f"opt.m.{idx}"] = m
            out[f"opt.v.{idx}"] = v
        return out

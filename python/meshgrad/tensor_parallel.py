"""Raw Megatron Tensor Parallelism (Column/Row Linear) + Sequence Parallelism over miniccl."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comm import AllReduceAlgo, ProcessGroup, ReduceOp


class _CopyToModelParallelRegion(torch.autograd.Function):
    """Megatron 'f' operator: Identity forward, AllReduce(Sum) backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_pg: Optional[ProcessGroup]) -> torch.Tensor:
        ctx.tp_pg = tp_pg
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        tp_pg: Optional[ProcessGroup] = ctx.tp_pg
        if tp_pg is not None and tp_pg.world_size > 1:
            grad_out = grad_output.contiguous().clone()
            tp_pg.all_reduce(grad_out, ReduceOp.SUM, AllReduceAlgo.AUTO)
            return grad_out, None
        return grad_output, None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """Megatron 'g' operator: AllReduce(Sum) forward, Identity backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_pg: Optional[ProcessGroup]) -> torch.Tensor:
        if tp_pg is not None and tp_pg.world_size > 1:
            out = x.contiguous().clone()
            tp_pg.all_reduce(out, ReduceOp.SUM, AllReduceAlgo.AUTO)
            return out
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    """
    Sequence Parallelism gather along sequence-first dim 0:
      Forward:  [S/T, B, H] -> AllGather -> [S, B, H]
      Backward: [S, B, H]   -> ReduceScatter(Sum) -> [S/T, B, H]
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_pg: Optional[ProcessGroup]) -> torch.Tensor:
        ctx.tp_pg = tp_pg
        if tp_pg is None or tp_pg.world_size <= 1:
            return x
        x_contig = x.contiguous()
        out_shape = (x_contig.shape[0] * tp_pg.world_size,) + x_contig.shape[1:]
        out = torch.empty(out_shape, dtype=x_contig.dtype, device=x_contig.device)
        tp_pg.all_gather(x_contig, out, AllReduceAlgo.RING)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        tp_pg: Optional[ProcessGroup] = ctx.tp_pg
        if tp_pg is None or tp_pg.world_size <= 1:
            return grad_output, None
        g = grad_output.contiguous()
        out_shape = (g.shape[0] // tp_pg.world_size,) + g.shape[1:]
        out = torch.empty(out_shape, dtype=g.dtype, device=g.device)
        tp_pg.reduce_scatter(g, out, ReduceOp.SUM, AllReduceAlgo.RING)
        return out, None


class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    """
    Sequence Parallelism reduce-scatter along sequence-first dim 0:
      Forward:  [S, B, H]   -> ReduceScatter(Sum) -> [S/T, B, H]
      Backward: [S/T, B, H] -> AllGather -> [S, B, H]
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_pg: Optional[ProcessGroup]) -> torch.Tensor:
        ctx.tp_pg = tp_pg
        if tp_pg is None or tp_pg.world_size <= 1:
            return x
        x_contig = x.contiguous()
        if x_contig.shape[0] % tp_pg.world_size != 0:
            raise ValueError(
                f"Sequence length ({x_contig.shape[0]}) must be divisible by tp_size ({tp_pg.world_size})"
            )
        out_shape = (x_contig.shape[0] // tp_pg.world_size,) + x_contig.shape[1:]
        out = torch.empty(out_shape, dtype=x_contig.dtype, device=x_contig.device)
        tp_pg.reduce_scatter(x_contig, out, ReduceOp.SUM, AllReduceAlgo.RING)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        tp_pg: Optional[ProcessGroup] = ctx.tp_pg
        if tp_pg is None or tp_pg.world_size <= 1:
            return grad_output, None
        g = grad_output.contiguous()
        out_shape = (g.shape[0] * tp_pg.world_size,) + g.shape[1:]
        out = torch.empty(out_shape, dtype=g.dtype, device=g.device)
        tp_pg.all_gather(g, out, AllReduceAlgo.RING)
        return out, None


class _ScatterToSequenceParallelRegion(torch.autograd.Function):
    """
    Sequence Parallelism scatter along sequence-first dim 0:
      Forward:  [S, B, H]   -> slice local chunk -> [S/T, B, H]
      Backward: [S/T, B, H] -> AllGather         -> [S, B, H]
    Ensures replicated upstream embeddings receive the full sequence gradient on every TP rank!
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_pg: Optional[ProcessGroup]) -> torch.Tensor:
        ctx.tp_pg = tp_pg
        if tp_pg is None or tp_pg.world_size <= 1:
            return x
        if x.shape[0] % tp_pg.world_size != 0:
            raise ValueError(
                f"Sequence length ({x.shape[0]}) must be divisible by tp_size ({tp_pg.world_size})"
            )
        return torch.chunk(x, tp_pg.world_size, dim=0)[tp_pg.rank].contiguous()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        tp_pg: Optional[ProcessGroup] = ctx.tp_pg
        if tp_pg is None or tp_pg.world_size <= 1:
            return grad_output, None
        g = grad_output.contiguous()
        out_shape = (g.shape[0] * tp_pg.world_size,) + g.shape[1:]
        out = torch.empty(out_shape, dtype=g.dtype, device=g.device)
        tp_pg.all_gather(g, out, AllReduceAlgo.RING)
        return out, None


def scatter_to_sequence_parallel(
    x: torch.Tensor, tp_pg: Optional[ProcessGroup]
) -> torch.Tensor:
    """Differentiable scatter [S, B, H] -> [S/T, B, H] for rank's sequence shard."""
    return _ScatterToSequenceParallelRegion.apply(x, tp_pg)


def gather_from_sequence_parallel(
    x: torch.Tensor, tp_pg: Optional[ProcessGroup]
) -> torch.Tensor:
    """Differentiable AllGather [S/T, B, H] -> [S, B, H]."""
    return _GatherFromSequenceParallelRegion.apply(x, tp_pg)


class ColumnParallelLinear(nn.Module):
    """
    Column-parallel linear layer: Y_i = X @ W_i^T + b_i where W is split along out_features.
    Supports both standard Megatron TP and Sequence Parallelism (SP).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_pg: Optional[ProcessGroup] = None,
        bias: bool = True,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.tp_pg = tp_pg
        self.tp_size = tp_pg.world_size if tp_pg is not None else 1
        self.tp_rank = tp_pg.rank if tp_pg is not None else 0
        self.sequence_parallel = sequence_parallel and (self.tp_size > 1)
        if out_features % self.tp_size != 0:
            raise ValueError(
                f"out_features ({out_features}) must be divisible by tp_size ({self.tp_size})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.local_out_features = out_features // self.tp_size

        self.weight = nn.Parameter(torch.empty(self.local_out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.local_out_features))
        else:
            self.register_parameter("bias", None)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def load_from_full_weight(
        self, full_weight: torch.Tensor, full_bias: Optional[torch.Tensor] = None
    ) -> None:
        """Load exact TP slice from a full unsharded [out_features, in_features] weight."""
        lo = self.tp_rank * self.local_out_features
        hi = lo + self.local_out_features
        with torch.no_grad():
            self.weight.copy_(full_weight[lo:hi])
            if self.bias is not None and full_bias is not None:
                self.bias.copy_(full_bias[lo:hi])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sequence_parallel:
            x_parallel = _GatherFromSequenceParallelRegion.apply(x, self.tp_pg)
        else:
            x_parallel = _CopyToModelParallelRegion.apply(x, self.tp_pg)
        return F.linear(x_parallel, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """
    Row-parallel linear layer: Y = sum_i (X_i @ W_i^T) + b where W is split along in_features.
    Supports both standard Megatron TP (AllReduce) and Sequence Parallelism (ReduceScatter).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_pg: Optional[ProcessGroup] = None,
        bias: bool = True,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.tp_pg = tp_pg
        self.tp_size = tp_pg.world_size if tp_pg is not None else 1
        self.tp_rank = tp_pg.rank if tp_pg is not None else 0
        self.sequence_parallel = sequence_parallel and (self.tp_size > 1)
        if in_features % self.tp_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by tp_size ({self.tp_size})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.local_in_features = in_features // self.tp_size

        self.weight = nn.Parameter(torch.empty(out_features, self.local_in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def load_from_full_weight(
        self, full_weight: torch.Tensor, full_bias: Optional[torch.Tensor] = None
    ) -> None:
        """Load exact TP slice from a full unsharded [out_features, in_features] weight."""
        lo = self.tp_rank * self.local_in_features
        hi = lo + self.local_in_features
        with torch.no_grad():
            self.weight.copy_(full_weight[:, lo:hi])
            if self.bias is not None and full_bias is not None:
                self.bias.copy_(full_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_partial = F.linear(x, self.weight, None)
        if self.sequence_parallel:
            out = _ReduceScatterToSequenceParallelRegion.apply(out_partial, self.tp_pg)
            if self.bias is not None:
                b = _CopyToModelParallelRegion.apply(self.bias, self.tp_pg)
                out = out + b
            return out
        out = _ReduceFromModelParallelRegion.apply(out_partial, self.tp_pg)
        if self.bias is not None:
            out = out + self.bias
        return out


class SequenceParallelRMSNorm(nn.Module):
    """
    RMSNorm compatible with both standard replicated TP and Megatron Sequence Parallelism.

    In SP mode, activations are sharded along sequence dim 0 ([S/T, B, H]) while `weight`
    is replicated. Wrapping `weight` in _CopyToModelParallelRegion automatically AllReduces
    weight gradients across TP ranks during backward so all ranks stay bit-consistent.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        tp_pg: Optional[ProcessGroup] = None,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.tp_pg = tp_pg
        self.sequence_parallel = sequence_parallel and (
            tp_pg is not None and tp_pg.world_size > 1
        )
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = (
            _CopyToModelParallelRegion.apply(self.weight, self.tp_pg)
            if self.sequence_parallel
            else self.weight
        )
        return x * rms * w

"""Clean GPT-style Transformer supporting single-rank, FSDP, Megatron TP+SP, and 1F1B PP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comm import ProcessGroup
from .tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    SequenceParallelRMSNorm,
    gather_from_sequence_parallel,
    scatter_to_sequence_parallel,
)


@dataclass
class GPTConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 256
    max_seq_len: int = 64
    eps: float = 1e-6


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with head-sharded Megatron Column/Row TP."""

    def __init__(
        self,
        cfg: GPTConfig,
        tp_pg: Optional[ProcessGroup] = None,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        tp_size = tp_pg.world_size if tp_pg is not None else 1
        if cfg.n_heads % tp_size != 0:
            raise ValueError(f"n_heads ({cfg.n_heads}) must be divisible by tp_size ({tp_size})")
        self.cfg = cfg
        self.tp_size = tp_size
        self.local_heads = cfg.n_heads // tp_size
        self.head_dim = cfg.d_model // cfg.n_heads

        # Separate Q, K, V column-parallel projections make weight slicing 100% transparent
        self.q_proj = ColumnParallelLinear(
            cfg.d_model, cfg.d_model, tp_pg=tp_pg, bias=False, sequence_parallel=sequence_parallel
        )
        self.k_proj = ColumnParallelLinear(
            cfg.d_model, cfg.d_model, tp_pg=tp_pg, bias=False, sequence_parallel=sequence_parallel
        )
        self.v_proj = ColumnParallelLinear(
            cfg.d_model, cfg.d_model, tp_pg=tp_pg, bias=False, sequence_parallel=sequence_parallel
        )
        self.o_proj = RowParallelLinear(
            cfg.d_model, cfg.d_model, tp_pg=tp_pg, bias=False, sequence_parallel=sequence_parallel
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [S/T, B, H] if SP else [S, B, H]
        # q, k, v: [S, B, H/T]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        s, b, _ = q.shape
        q = q.view(s, b, self.local_heads, self.head_dim).permute(1, 2, 0, 3)  # [B, h_loc, S, d]
        k = k.view(s, b, self.local_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(s, b, self.local_heads, self.head_dim).permute(1, 2, 0, 3)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal_mask = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # [B, h_loc, S, d]
        out = out.permute(2, 0, 1, 3).contiguous().view(s, b, self.local_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    """Feed-forward block with Megatron Column/Row TP + GELU."""

    def __init__(
        self,
        cfg: GPTConfig,
        tp_pg: Optional[ProcessGroup] = None,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            cfg.d_model, cfg.d_ff, tp_pg=tp_pg, bias=True, sequence_parallel=sequence_parallel
        )
        self.fc2 = RowParallelLinear(
            cfg.d_ff, cfg.d_model, tp_pg=tp_pg, bias=True, sequence_parallel=sequence_parallel
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm GPT block supporting replicated TP or Sequence Parallelism."""

    def __init__(
        self,
        cfg: GPTConfig,
        tp_pg: Optional[ProcessGroup] = None,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.ln1 = SequenceParallelRMSNorm(
            cfg.d_model, eps=cfg.eps, tp_pg=tp_pg, sequence_parallel=sequence_parallel
        )
        self.attn = CausalSelfAttention(cfg, tp_pg=tp_pg, sequence_parallel=sequence_parallel)
        self.ln2 = SequenceParallelRMSNorm(
            cfg.d_model, eps=cfg.eps, tp_pg=tp_pg, sequence_parallel=sequence_parallel
        )
        self.mlp = MLP(cfg, tp_pg=tp_pg, sequence_parallel=sequence_parallel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def load_from_full_block(self, full_block: "TransformerBlock") -> None:
        with torch.no_grad():
            self.ln1.weight.copy_(full_block.ln1.weight)
            self.ln2.weight.copy_(full_block.ln2.weight)
        self.attn.q_proj.load_from_full_weight(full_block.attn.q_proj.weight)
        self.attn.k_proj.load_from_full_weight(full_block.attn.k_proj.weight)
        self.attn.v_proj.load_from_full_weight(full_block.attn.v_proj.weight)
        self.attn.o_proj.load_from_full_weight(full_block.attn.o_proj.weight)
        self.mlp.fc1.load_from_full_weight(full_block.mlp.fc1.weight, full_block.mlp.fc1.bias)
        self.mlp.fc2.load_from_full_weight(full_block.mlp.fc2.weight, full_block.mlp.fc2.bias)


class MiniGPT(nn.Module):
    """Full GPT-style model supporting single-rank, FSDP, and Megatron TP + SP."""

    def __init__(
        self,
        cfg: GPTConfig,
        tp_pg: Optional[ProcessGroup] = None,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.config = cfg
        self.tp_pg = tp_pg
        self.sequence_parallel = sequence_parallel and (
            tp_pg is not None and tp_pg.world_size > 1
        )
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg, tp_pg=tp_pg, sequence_parallel=self.sequence_parallel)
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = SequenceParallelRMSNorm(
            cfg.d_model, eps=cfg.eps, tp_pg=None, sequence_parallel=False
        )
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def load_from_full_model(self, full: "MiniGPT") -> None:
        """Shard a single-rank reference MiniGPT deterministically into this TP rank."""
        with torch.no_grad():
            self.tok_emb.weight.copy_(full.tok_emb.weight)
            self.ln_f.weight.copy_(full.ln_f.weight)
            self.lm_head.weight.copy_(full.lm_head.weight)
        for local_blk, full_blk in zip(self.blocks, full.blocks):
            local_blk.load_from_full_block(full_blk)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, S] -> sequence-first [S, B, H]
        x = self.tok_emb(input_ids).transpose(0, 1).contiguous()
        if self.sequence_parallel:
            x = scatter_to_sequence_parallel(x, self.tp_pg)
        for blk in self.blocks:
            x = blk(x)
        if self.sequence_parallel:
            x = gather_from_sequence_parallel(x, self.tp_pg)
        logits = self.lm_head(self.ln_f(x))  # [S, B, V]
        return logits.transpose(0, 1).contiguous()  # [B, S, V]


class MiniGPTStage(nn.Module):
    """One pipeline stage of MiniGPT for 1F1B Pipeline Parallelism (with optional TP + SP)."""

    def __init__(
        self,
        cfg: GPTConfig,
        stage_rank: int,
        pp_size: int,
        tp_pg: Optional[ProcessGroup] = None,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        if cfg.n_layers % pp_size != 0:
            raise ValueError(f"n_layers ({cfg.n_layers}) must be divisible by pp_size ({pp_size})")
        self.config = cfg
        self.stage_rank = stage_rank
        self.pp_size = pp_size
        self.tp_pg = tp_pg
        self.sequence_parallel = sequence_parallel and (
            tp_pg is not None and tp_pg.world_size > 1
        )
        self.layers_per_stage = cfg.n_layers // pp_size
        self.layer_start = stage_rank * self.layers_per_stage

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model) if stage_rank == 0 else None
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg, tp_pg=tp_pg, sequence_parallel=self.sequence_parallel)
                for _ in range(self.layers_per_stage)
            ]
        )
        if stage_rank == pp_size - 1:
            self.ln_f = SequenceParallelRMSNorm(
                cfg.d_model, eps=cfg.eps, tp_pg=None, sequence_parallel=False
            )
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        else:
            self.ln_f = None
            self.lm_head = None

    def load_from_full_model(self, full: MiniGPT) -> None:
        with torch.no_grad():
            if self.tok_emb is not None:
                self.tok_emb.weight.copy_(full.tok_emb.weight)
            if self.ln_f is not None and self.lm_head is not None:
                self.ln_f.weight.copy_(full.ln_f.weight)
                self.lm_head.weight.copy_(full.lm_head.weight)
        for i, blk in enumerate(self.blocks):
            blk.load_from_full_block(full.blocks[self.layer_start + i])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stage_rank == 0:
            assert self.tok_emb is not None
            # x is input_ids [B, S] -> [S, B, H] (or [S/T, B, H] if SP)
            x = self.tok_emb(x).transpose(0, 1).contiguous()
            if self.sequence_parallel:
                x = scatter_to_sequence_parallel(x, self.tp_pg)
        for blk in self.blocks:
            x = blk(x)
        if self.stage_rank == self.pp_size - 1:
            assert self.ln_f is not None and self.lm_head is not None
            if self.sequence_parallel:
                x = gather_from_sequence_parallel(x, self.tp_pg)
            logits = self.lm_head(self.ln_f(x))  # [S, B, V]
            return logits.transpose(0, 1).contiguous()  # [B, S, V]
        return x

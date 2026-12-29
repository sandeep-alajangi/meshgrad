"""Raw 1F1B (One-Forward-One-Backward) Pipeline Parallelism scheduler over C++ miniccl P2P."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comm import AllReduceAlgo, ProcessGroup, ReduceOp


@dataclass
class PipelineStepStats:
    stage_rank: int
    pp_size: int
    num_microbatches: int
    total_wall_ms: float
    active_compute_ms: float
    comm_wait_ms: float
    measured_bubble_fraction: float
    theoretical_bubble_fraction: float
    max_inflight_activations: int
    events: List[Tuple[str, int, float, float]] = field(default_factory=list)


class Pipeline1F1BEngine:
    """
    First-principles non-interleaved 1F1B Pipeline Parallelism scheduler:
      1. Warmup:       P - 1 - stage_rank forward-only microbatches
      2. Steady-State: M - (P - 1 - stage_rank) alternating 1F -> 1B steps
      3. Cooldown:     P - 1 - stage_rank backward-only microbatches

    Peak activation memory per stage is bounded by O(P - stage_rank) instead of GPipe's O(M).
    Analytical bubble fraction: f_bubble = (P - 1) / (M + P - 1).
    """

    # Disjoint high-bit tag namespaces prevent TAG_FWD + mb colliding with TAG_BWD + mb
    # for arbitrary microbatch counts M (e.g. M >= 101).
    TAG_FWD = 0x10000000
    TAG_BWD = 0x20000000

    def __init__(
        self,
        stage_module: nn.Module,
        pp_pg: ProcessGroup,
        dp_pg: Optional[ProcessGroup] = None,
        act_shape: Tuple[int, ...] = (),
        dtype: torch.dtype = torch.float32,
    ):
        self.stage = stage_module
        self.pp_pg = pp_pg
        self.dp_pg = dp_pg
        self.stage_rank = pp_pg.rank
        self.pp_size = pp_pg.world_size
        self.act_shape = act_shape
        self.dtype = dtype

    @property
    def is_first_stage(self) -> bool:
        return self.stage_rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.stage_rank == self.pp_size - 1

    def _recv_fwd(self, mb_idx: int) -> torch.Tensor:
        buf = torch.empty(self.act_shape, dtype=self.dtype)
        self.pp_pg.recv(buf, src=self.stage_rank - 1, tag=self.TAG_FWD + mb_idx)
        buf.requires_grad_(True)
        return buf

    def _send_fwd(self, tensor: torch.Tensor, mb_idx: int) -> None:
        self.pp_pg.send(tensor.detach().contiguous(), dst=self.stage_rank + 1, tag=self.TAG_FWD + mb_idx)

    def _recv_bwd(self, mb_idx: int) -> torch.Tensor:
        buf = torch.empty(self.act_shape, dtype=self.dtype)
        self.pp_pg.recv(buf, src=self.stage_rank + 1, tag=self.TAG_BWD + mb_idx)
        return buf

    def _send_bwd(self, grad: torch.Tensor, mb_idx: int) -> None:
        self.pp_pg.send(grad.detach().contiguous(), dst=self.stage_rank - 1, tag=self.TAG_BWD + mb_idx)

    def run_step(
        self,
        microbatch_inputs: Optional[List[torch.Tensor]],
        microbatch_targets: Optional[List[torch.Tensor]],
        num_microbatches: int,
        schedule: str = "1f1b",
    ) -> Tuple[Optional[float], PipelineStepStats]:
        """
        Execute one full forward + backward pass over `num_microbatches` using either:
          - `schedule="1f1b"` (default): bounded O(P - stage_rank) peak in-flight activations
          - `schedule="gpipe"`: all-forward then all-backward baseline (O(M) peak activations)

        Returns (mean_loss broadcast to all stages, PipelineStepStats).
        Gradients are accumulated across all microbatches with exact 1/M scaling
        (and optional DP AllReduce(Avg) if dp_pg.world_size > 1).
        """
        if num_microbatches < 1:
            raise ValueError(f"num_microbatches must be >= 1, got {num_microbatches}")
        if schedule not in ("1f1b", "gpipe"):
            raise ValueError(f"Unknown pipeline schedule '{schedule}' (expected '1f1b' or 'gpipe')")

        P = self.pp_size
        M = num_microbatches
        r = self.stage_rank
        num_warmup = min(M, P - 1 - r)
        num_steady = M - num_warmup

        inflight: deque = deque()
        max_inflight = 0
        total_loss_val = 0.0

        t_step0 = time.perf_counter()
        active_compute_s = 0.0
        comm_wait_s = 0.0
        events: List[Tuple[str, int, float, float]] = []

        def do_forward(mb: int) -> None:
            nonlocal active_compute_s, comm_wait_s, max_inflight, total_loss_val
            if self.is_first_stage:
                assert microbatch_inputs is not None
                x_in = microbatch_inputs[mb]
            else:
                tw0 = time.perf_counter()
                x_in = self._recv_fwd(mb)
                comm_wait_s += time.perf_counter() - tw0

            tc0 = time.perf_counter()
            out = self.stage(x_in)
            if self.is_last_stage:
                assert microbatch_targets is not None
                # out: [B_mb, S, V], target: [B_mb, S]
                loss = F.cross_entropy(
                    out.reshape(-1, out.size(-1)), microbatch_targets[mb].reshape(-1)
                ) / float(M)
                total_loss_val += float(loss.detach().item())
                tc1 = time.perf_counter()
                active_compute_s += tc1 - tc0
                events.append(("F", mb, (tc0 - t_step0) * 1000.0, (tc1 - tc0) * 1000.0))
                inflight.append((mb, x_in, loss))
            else:
                tc1 = time.perf_counter()
                active_compute_s += tc1 - tc0
                events.append(("F", mb, (tc0 - t_step0) * 1000.0, (tc1 - tc0) * 1000.0))
                tw0 = time.perf_counter()
                self._send_fwd(out, mb)
                comm_wait_s += time.perf_counter() - tw0
                inflight.append((mb, x_in, out))

            if len(inflight) > max_inflight:
                max_inflight = len(inflight)

        def do_backward(lifo: bool = False) -> None:
            nonlocal active_compute_s, comm_wait_s
            mb, x_in, out_or_loss = inflight.pop() if lifo else inflight.popleft()
            if self.is_last_stage:
                tc0 = time.perf_counter()
                out_or_loss.backward()
                tc1 = time.perf_counter()
                active_compute_s += tc1 - tc0
                events.append(("B", mb, (tc0 - t_step0) * 1000.0, (tc1 - tc0) * 1000.0))
            else:
                tw0 = time.perf_counter()
                grad_out = self._recv_bwd(mb)
                comm_wait_s += time.perf_counter() - tw0
                tc0 = time.perf_counter()
                torch.autograd.backward(out_or_loss, grad_out)
                tc1 = time.perf_counter()
                active_compute_s += tc1 - tc0
                events.append(("B", mb, (tc0 - t_step0) * 1000.0, (tc1 - tc0) * 1000.0))

            if not self.is_first_stage:
                assert x_in.grad is not None
                tw0 = time.perf_counter()
                self._send_bwd(x_in.grad, mb)
                comm_wait_s += time.perf_counter() - tw0

        if schedule == "gpipe":
            # GPipe baseline: all M forwards (holding O(M) activations), then all M backwards (LIFO).
            for mb in range(M):
                do_forward(mb)
            for _ in range(M):
                do_backward(lifo=True)
        else:
            # Phase 1: Warmup (forward-only)
            for mb in range(num_warmup):
                do_forward(mb)

            # Phase 2: 1F1B Steady-State (1 forward -> 1 backward)
            for i in range(num_steady):
                do_forward(num_warmup + i)
                do_backward(lifo=False)

            # Phase 3: Cooldown (drain remaining backward microbatches)
            for _ in range(num_warmup):
                do_backward(lifo=False)

        # Sync across DP replicas if hybrid PP x DP is enabled
        if self.dp_pg is not None and self.dp_pg.world_size > 1:
            for p in self.stage.parameters():
                if p.grad is not None:
                    self.dp_pg.all_reduce(p.grad, ReduceOp.AVG, AllReduceAlgo.AUTO)

        t_step1 = time.perf_counter()
        wall_ms = (t_step1 - t_step0) * 1000.0
        active_ms = active_compute_s * 1000.0
        wait_ms = comm_wait_s * 1000.0
        measured_bubble = max(0.0, 1.0 - (active_ms / wall_ms)) if wall_ms > 0.0 else 0.0
        theoretical_bubble = float(P - 1) / float(M + P - 1) if P > 1 else 0.0

        # Broadcast scalar loss from last stage to all pipeline stages for unified logging
        loss_tensor = torch.tensor([total_loss_val], dtype=torch.float32)
        if P > 1:
            self.pp_pg.broadcast(loss_tensor, root=P - 1)

        stats = PipelineStepStats(
            stage_rank=r,
            pp_size=P,
            num_microbatches=M,
            total_wall_ms=wall_ms,
            active_compute_ms=active_ms,
            comm_wait_ms=wait_ms,
            measured_bubble_fraction=measured_bubble,
            theoretical_bubble_fraction=theoretical_bubble,
            max_inflight_activations=max_inflight,
            events=events,
        )
        return float(loss_tensor.item()), stats

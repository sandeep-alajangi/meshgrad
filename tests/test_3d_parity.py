"""
Multi-process numerical parity & fault-tolerance test suite for meshgrad 3D parallelism.

Every distributed test spawns real OS worker processes communicating exclusively over
C++20 libminiccl_c POSIX shared memory (ZERO torch.distributed / FSDP / DDP wrappers).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from meshgrad import (  # noqa: E402
    AsyncCheckpointerPy,
    DeviceMesh3D,
    GPTConfig,
    MiniGPT,
    MiniGPTStage,
    Pipeline1F1BEngine,
    ProcessGroup,
    RawFSDPModel,
    ShardedAdamW,
)


def _make_deterministic_problem(
    seed: int = 42, steps: int = 5, global_batch: int = 8, seq_len: int = 16
) -> Tuple[GPTConfig, MiniGPT, List[Tuple[torch.Tensor, torch.Tensor]]]:
    torch.manual_seed(seed)
    cfg = GPTConfig(
        vocab_size=128, d_model=64, n_heads=4, n_layers=4, d_ff=128, max_seq_len=seq_len
    )
    ref_model = MiniGPT(cfg)
    batches = []
    for _ in range(steps):
        x = torch.randint(0, cfg.vocab_size, (global_batch, seq_len), dtype=torch.long)
        y = torch.randint(0, cfg.vocab_size, (global_batch, seq_len), dtype=torch.long)
        batches.append((x, y))
    return cfg, ref_model, batches


def _run_single_rank_baseline(
    lr: float = 2e-3, steps: int = 5, global_batch: int = 8, seq_len: int = 16
) -> Tuple[List[float], Dict[str, torch.Tensor]]:
    torch.set_num_threads(1)
    cfg, model, batches = _make_deterministic_problem(
        seed=42, steps=steps, global_batch=global_batch, seq_len=seq_len
    )
    opt = ShardedAdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses: List[float] = []
    for x, y in batches:
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return losses, final_state


# ---------------------------------------------------------------------------
# Worker functions (top-level for macOS 'spawn' multiprocessing)
# ---------------------------------------------------------------------------
def _worker_fsdp(rank: int, world_size: int, rdv: str, lr: float, steps: int, q: mp.Queue) -> None:
    torch.set_num_threads(1)
    cfg, ref_model, batches = _make_deterministic_problem(seed=42, steps=steps)
    pg = ProcessGroup.create_shm(rank, world_size, rdv)
    try:
        fsdp_model = RawFSDPModel(ref_model, dp_pg=pg, prefetch_overlap=True)
        opt = ShardedAdamW(fsdp_model.parameters(), lr=lr, weight_decay=0.01)

        losses: List[float] = []
        for x_global, y_global in batches:
            local_b = x_global.size(0) // world_size
            x = x_global[rank * local_b : (rank + 1) * local_b]
            y = y_global[rank * local_b : (rank + 1) * local_b]

            opt.zero_grad()
            logits = fsdp_model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
            loss.backward()
            opt.step()

            loss_t = torch.tensor([float(loss.item())], dtype=torch.float32)
            pg.all_reduce(loss_t, op=1)  # ReduceOp.AVG
            losses.append(float(loss_t.item()))

        emb_state = fsdp_model.embed_unit.gather_full_state_dict()
        if rank == 0:
            q.put(
                {
                    "losses": losses,
                    "shard_params": fsdp_model.shard_param_count(),
                    "full_params": fsdp_model.full_param_count(),
                    "tok_emb_weight": emb_state["weight"].numpy(),
                }
            )
        fsdp_model.close()
    finally:
        pg.close()


def _worker_tp(
    rank: int,
    world_size: int,
    rdv: str,
    sequence_parallel: bool,
    lr: float,
    steps: int,
    q: mp.Queue,
) -> None:
    torch.set_num_threads(1)
    cfg, ref_model, batches = _make_deterministic_problem(seed=42, steps=steps)
    tp_pg = ProcessGroup.create_shm(rank, world_size, rdv)
    try:
        model = MiniGPT(cfg, tp_pg=tp_pg, sequence_parallel=sequence_parallel)
        model.load_from_full_model(ref_model)
        opt = ShardedAdamW(model.parameters(), lr=lr, weight_decay=0.01)

        losses: List[float] = []
        for x, y in batches:
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        if rank == 0:
            q.put(
                {
                    "losses": losses,
                    "tok_emb_weight": model.tok_emb.weight.detach().numpy(),
                    "ln1_weight": model.blocks[0].ln1.weight.detach().numpy(),
                }
            )
    finally:
        tp_pg.close()


def _worker_pp_1f1b(
    rank: int,
    world_size: int,
    rdv: str,
    num_microbatches: int,
    lr: float,
    steps: int,
    q: mp.Queue,
) -> None:
    torch.set_num_threads(1)
    global_batch = 8
    seq_len = 16
    cfg, ref_model, batches = _make_deterministic_problem(
        seed=42, steps=steps, global_batch=global_batch, seq_len=seq_len
    )
    pp_pg = ProcessGroup.create_shm(rank, world_size, rdv)
    try:
        stage = MiniGPTStage(cfg, stage_rank=rank, pp_size=world_size)
        stage.load_from_full_model(ref_model)
        opt = ShardedAdamW(stage.parameters(), lr=lr, weight_decay=0.01)

        mb_size = global_batch // num_microbatches
        # Inter-stage activation layout is sequence-first [S, B_mb, H]
        engine = Pipeline1F1BEngine(
            stage_module=stage, pp_pg=pp_pg, act_shape=(seq_len, mb_size, cfg.d_model)
        )

        losses: List[float] = []
        max_inflight = 0
        theo_bubble = 0.0
        for x_global, y_global in batches:
            opt.zero_grad()
            mb_x = list(x_global.chunk(num_microbatches, dim=0)) if rank == 0 else None
            mb_y = (
                list(y_global.chunk(num_microbatches, dim=0))
                if rank == world_size - 1
                else None
            )
            loss_val, stats = engine.run_step(mb_x, mb_y, num_microbatches=num_microbatches)
            opt.step()
            losses.append(loss_val)
            max_inflight = max(max_inflight, stats.max_inflight_activations)
            theo_bubble = stats.theoretical_bubble_fraction

        q.put(
            {
                "rank": rank,
                "losses": losses,
                "max_inflight": max_inflight,
                "theo_bubble": theo_bubble,
            }
        )
    finally:
        pp_pg.close()


def _worker_hybrid_fsdp_tp(
    rank: int, world_size: int, rdv: str, lr: float, steps: int, q: mp.Queue
) -> None:
    torch.set_num_threads(1)
    cfg, ref_model, batches = _make_deterministic_problem(seed=42, steps=steps)
    world_pg = ProcessGroup.create_shm(rank, world_size, rdv)
    mesh = DeviceMesh3D(world_pg, dp_size=2, tp_size=2, pp_size=1)
    try:
        tp_model = MiniGPT(cfg, tp_pg=mesh.tp_pg, sequence_parallel=True)
        tp_model.load_from_full_model(ref_model)
        fsdp_model = RawFSDPModel(tp_model, dp_pg=mesh.dp_pg, prefetch_overlap=True)
        opt = ShardedAdamW(fsdp_model.parameters(), lr=lr, weight_decay=0.01)

        losses: List[float] = []
        for x_global, y_global in batches:
            local_b = x_global.size(0) // mesh.dp_size
            x = x_global[mesh.dp_rank * local_b : (mesh.dp_rank + 1) * local_b]
            y = y_global[mesh.dp_rank * local_b : (mesh.dp_rank + 1) * local_b]

            opt.zero_grad()
            logits = fsdp_model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
            loss.backward()
            opt.step()

            loss_t = torch.tensor([float(loss.item())], dtype=torch.float32)
            mesh.dp_pg.all_reduce(loss_t, op=1)  # AVG across DP
            losses.append(float(loss_t.item()))

        if rank == 0:
            q.put({"losses": losses})
        fsdp_model.close()
    finally:
        mesh.close()
        world_pg.close()


def _worker_hybrid_pp_tp(
    rank: int, world_size: int, rdv: str, lr: float, steps: int, q: mp.Queue
) -> None:
    torch.set_num_threads(1)
    global_batch = 8
    seq_len = 16
    num_microbatches = 4
    cfg, ref_model, batches = _make_deterministic_problem(
        seed=42, steps=steps, global_batch=global_batch, seq_len=seq_len
    )
    world_pg = ProcessGroup.create_shm(rank, world_size, rdv)
    mesh = DeviceMesh3D(world_pg, dp_size=1, tp_size=2, pp_size=2)
    try:
        stage = MiniGPTStage(
            cfg, stage_rank=mesh.pp_rank, pp_size=mesh.pp_size, tp_pg=mesh.tp_pg, sequence_parallel=False
        )
        stage.load_from_full_model(ref_model)
        opt = ShardedAdamW(stage.parameters(), lr=lr, weight_decay=0.01)
        mb_size = global_batch // num_microbatches
        engine = Pipeline1F1BEngine(
            stage_module=stage,
            pp_pg=mesh.pp_pg,
            dp_pg=mesh.dp_pg,
            act_shape=(seq_len, mb_size, cfg.d_model),
        )

        losses: List[float] = []
        for x_global, y_global in batches:
            opt.zero_grad()
            mb_x = list(x_global.chunk(num_microbatches, dim=0)) if mesh.pp_rank == 0 else None
            mb_y = (
                list(y_global.chunk(num_microbatches, dim=0))
                if mesh.pp_rank == mesh.pp_size - 1
                else None
            )
            loss_val, _ = engine.run_step(mb_x, mb_y, num_microbatches=num_microbatches)
            opt.step()
            losses.append(loss_val)

        if rank == 0:
            q.put({"losses": losses})
    finally:
        mesh.close()
        world_pg.close()


def _worker_elastic_fsdp(
    rank: int,
    world_size: int,
    rdv: str,
    ckpt_dir: str,
    start_step: int,
    end_step: int,
    total_steps: int,
    wait_for_kill: bool,
    lr: float,
    q: mp.Queue,
) -> None:
    torch.set_num_threads(1)
    cfg, ref_model, batches = _make_deterministic_problem(seed=42, steps=total_steps)
    pg = ProcessGroup.create_shm(rank, world_size, rdv)
    ckpt = AsyncCheckpointerPy(ckpt_dir, fsync_enabled=True)
    try:
        fsdp_model = RawFSDPModel(ref_model, dp_pg=pg, prefetch_overlap=True)
        opt = ShardedAdamW(fsdp_model.parameters(), lr=lr, weight_decay=0.01)

        def full_ckpt_dict() -> Dict[str, torch.Tensor]:
            d = {f"p.{i}": p for i, p in enumerate(fsdp_model.parameters())}
            d.update(opt.state_tensors())
            return d

        if start_step > 0:
            AsyncCheckpointerPy.load_and_verify_into(
                ckpt_dir, step=start_step, rank=rank, target_state_dict=full_ckpt_dict()
            )
            opt.step_count = start_step

        losses: List[float] = []
        for step_idx in range(start_step, end_step):
            x_global, y_global = batches[step_idx]
            local_b = x_global.size(0) // world_size
            x = x_global[rank * local_b : (rank + 1) * local_b]
            y = y_global[rank * local_b : (rank + 1) * local_b]

            opt.zero_grad()
            logits = fsdp_model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
            loss.backward()
            opt.step()

            loss_t = torch.tensor([float(loss.item())], dtype=torch.float32)
            pg.all_reduce(loss_t, op=1)
            losses.append(float(loss_t.item()))

            if step_idx + 1 == end_step and wait_for_kill:
                ckpt.save_async(step=step_idx + 1, rank=rank, state_dict=full_ckpt_dict())
                ckpt.wait_all()
                pg.barrier()

        if rank == 0:
            q.put({"phase_losses": losses, "ckpt_committed": True})

        if wait_for_kill:
            # Hold alive briefly so parent can SIGKILL rank 2 simulating sudden node loss!
            time.sleep(10.0)
        fsdp_model.close()
    finally:
        ckpt.close()
        pg.close()


def _spawn_and_join(worker_fn, world_size: int, args_builder, expected_msgs: int = 1):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker_fn, args=args_builder(r, q)) for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = []
    try:
        # Drain mp.Queue BEFORE p.join() so large numpy payloads never block on pipe buffer!
        for _ in range(expected_msgs):
            results.append(q.get(timeout=45))
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f"Worker process {p.pid} failed with exitcode={p.exitcode}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=3)
            if p.is_alive():
                p.kill()
                p.join(timeout=2)
    return results


# ---------------------------------------------------------------------------
# Pytest Suite
# ---------------------------------------------------------------------------
def test_raw_fsdp_4rank_parity():
    baseline_losses, baseline_state = _run_single_rank_baseline(steps=5)
    rdv = f"fsdp4_{os.getpid()}_{time.time_ns() % 100000}"
    res = _spawn_and_join(
        _worker_fsdp, 4, lambda r, q: (r, 4, rdv, 2e-3, 5, q), expected_msgs=1
    )[0]
    # Verify true ~4x parameter sharding
    assert res["shard_params"] <= (res["full_params"] // 4) + 32
    max_loss_diff = max(abs(a - b) for a, b in zip(res["losses"], baseline_losses))
    assert max_loss_diff < 1e-4, f"FSDP loss parity diff={max_loss_diff}"

    weight_diff = float(
        (torch.from_numpy(res["tok_emb_weight"]) - baseline_state["tok_emb.weight"]).abs().max()
    )
    assert weight_diff < 1e-4, f"FSDP final weight parity diff={weight_diff}"


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_megatron_tp_and_sp_parity(sequence_parallel: bool):
    baseline_losses, baseline_state = _run_single_rank_baseline(steps=5)
    rdv = f"tp2_sp{int(sequence_parallel)}_{os.getpid()}_{time.time_ns() % 100000}"
    res = _spawn_and_join(
        _worker_tp, 2, lambda r, q: (r, 2, rdv, sequence_parallel, 2e-3, 5, q), expected_msgs=1
    )[0]
    max_loss_diff = max(abs(a - b) for a, b in zip(res["losses"], baseline_losses))
    assert max_loss_diff < 1e-4, f"TP(sp={sequence_parallel}) loss diff={max_loss_diff}"

    emb_diff = float(
        (torch.from_numpy(res["tok_emb_weight"]) - baseline_state["tok_emb.weight"]).abs().max()
    )
    ln_diff = float(
        (torch.from_numpy(res["ln1_weight"]) - baseline_state["blocks.0.ln1.weight"]).abs().max()
    )
    assert emb_diff < 1e-4, f"TP(sp={sequence_parallel}) emb weight diff={emb_diff}"
    assert ln_diff < 1e-4, f"TP(sp={sequence_parallel}) RMSNorm weight diff={ln_diff}"


def test_1f1b_pipeline_4rank_parity():
    baseline_losses, _ = _run_single_rank_baseline(steps=5, global_batch=8)
    rdv = f"pp4_{os.getpid()}_{time.time_ns() % 100000}"
    results = _spawn_and_join(
        _worker_pp_1f1b, 4, lambda r, q: (r, 4, rdv, 8, 2e-3, 5, q), expected_msgs=4
    )
    by_rank = {r["rank"]: r for r in results}

    max_loss_diff = max(
        abs(a - b) for a, b in zip(by_rank[3]["losses"], baseline_losses)
    )
    assert max_loss_diff < 1e-4, f"1F1B PP=4 loss parity diff={max_loss_diff}"

    # Verify strict 1F1B bounded activation memory: max_inflight == P - stage_rank!
    assert by_rank[0]["max_inflight"] == 4
    assert by_rank[1]["max_inflight"] == 3
    assert by_rank[2]["max_inflight"] == 2
    assert by_rank[3]["max_inflight"] == 1
    assert abs(by_rank[0]["theo_bubble"] - (3.0 / 11.0)) < 1e-6


def test_hybrid_2d_fsdp_x_tp_4rank_parity():
    baseline_losses, _ = _run_single_rank_baseline(steps=5)
    rdv = f"fsdptp_{os.getpid()}_{time.time_ns() % 100000}"
    res = _spawn_and_join(
        _worker_hybrid_fsdp_tp, 4, lambda r, q: (r, 4, rdv, 2e-3, 5, q), expected_msgs=1
    )[0]
    max_loss_diff = max(abs(a - b) for a, b in zip(res["losses"], baseline_losses))
    assert max_loss_diff < 1e-4, f"Hybrid 2x2 (FSDP x TP+SP) loss diff={max_loss_diff}"


def test_hybrid_2d_pp_x_tp_4rank_parity():
    baseline_losses, _ = _run_single_rank_baseline(steps=5)
    rdv = f"pptp_{os.getpid()}_{time.time_ns() % 100000}"
    res = _spawn_and_join(
        _worker_hybrid_pp_tp, 4, lambda r, q: (r, 4, rdv, 2e-3, 5, q), expected_msgs=1
    )[0]
    max_loss_diff = max(abs(a - b) for a, b in zip(res["losses"], baseline_losses))
    assert max_loss_diff < 1e-4, f"Hybrid 2x2 (PP x TP) loss diff={max_loss_diff}"


def test_rank_kill_elastic_restart_from_async_checkpoint():
    """
    Real SIGKILL fault-tolerance test:
      1. Train 4-rank FSDP for steps 1..3 and commit verified C++ AsyncCheckpointer shards.
      2. Hard-kill rank 2 with SIGKILL (simulating sudden GPU host crash) & tear down gang.
      3. Respawn 4 fresh ranks, discover latest committed step, CRC32+SHA-256 verify & restore
         sharded weights + AdamW m/v states, train steps 4..6.
      4. Prove combined 6-step loss curve matches an uninterrupted single-rank run (< 1e-4)!
    """
    baseline_losses, _ = _run_single_rank_baseline(steps=6)
    ctx = mp.get_context("spawn")

    with tempfile.TemporaryDirectory(prefix="meshgrad_elastic_") as ckpt_dir:
        # Phase 1: train steps 1..3 and commit verified checkpoint, then SIGKILL rank 2!
        q1 = ctx.Queue()
        rdv1 = f"pytest_elastic1_{os.getpid()}_{time.time_ns()}"
        procs1 = [
            ctx.Process(
                target=_worker_elastic_fsdp,
                args=(r, 4, rdv1, ckpt_dir, 0, 3, 6, True, 2e-3, q1),
            )
            for r in range(4)
        ]
        for p in procs1:
            p.start()

        phase1 = q1.get(timeout=45)
        assert phase1["ckpt_committed"] is True

        # Simulate sudden hard node crash on rank 2!
        os.kill(procs1[2].pid, signal.SIGKILL)
        procs1[2].join(timeout=5)
        assert procs1[2].exitcode == -signal.SIGKILL

        # Terminate remaining gang members cleanly
        for r, p in enumerate(procs1):
            if r != 2 and p.is_alive():
                p.terminate()
                p.join(timeout=5)

        latest = AsyncCheckpointerPy.find_latest_step(ckpt_dir)
        assert latest == 3, f"Expected committed step 3 after SIGKILL, got {latest}"

        # Phase 2: elastic restart from verified step 3 checkpoint -> train steps 4..6!
        q2 = ctx.Queue()
        rdv2 = f"pytest_elastic2_{os.getpid()}_{time.time_ns()}"
        procs2 = [
            ctx.Process(
                target=_worker_elastic_fsdp,
                args=(r, 4, rdv2, ckpt_dir, latest, 6, 6, False, 2e-3, q2),
            )
            for r in range(4)
        ]
        for p in procs2:
            p.start()
        phase2 = q2.get(timeout=45)
        for p in procs2:
            p.join(timeout=30)
            assert p.exitcode == 0, f"Restarted worker exited with {p.exitcode}"

        combined_losses = phase1["phase_losses"] + phase2["phase_losses"]
        assert len(combined_losses) == 6
        max_diff = max(abs(a - b) for a, b in zip(combined_losses, baseline_losses))
        assert max_diff < 1e-4, f"Elastic restart loss parity diff={max_diff}"


def _worker_pp_schedule(
    rank: int,
    world_size: int,
    rdv: str,
    num_microbatches: int,
    schedule: str,
    lr: float,
    steps: int,
    q: mp.Queue,
) -> None:
    torch.set_num_threads(1)
    global_batch = 8
    seq_len = 16
    cfg, ref_model, batches = _make_deterministic_problem(
        seed=42, steps=steps, global_batch=global_batch, seq_len=seq_len
    )
    pp_pg = ProcessGroup.create_shm(rank, world_size, rdv)
    try:
        stage = MiniGPTStage(cfg, stage_rank=rank, pp_size=world_size)
        stage.load_from_full_model(ref_model)
        opt = ShardedAdamW(stage.parameters(), lr=lr, weight_decay=0.01)
        mb_size = global_batch // num_microbatches
        engine = Pipeline1F1BEngine(
            stage_module=stage, pp_pg=pp_pg, act_shape=(seq_len, mb_size, cfg.d_model)
        )
        losses: List[float] = []
        max_inflight = 0
        for x_global, y_global in batches:
            opt.zero_grad()
            mb_x = list(x_global.chunk(num_microbatches, dim=0)) if rank == 0 else None
            mb_y = (
                list(y_global.chunk(num_microbatches, dim=0))
                if rank == world_size - 1
                else None
            )
            loss_val, stats = engine.run_step(
                mb_x, mb_y, num_microbatches=num_microbatches, schedule=schedule
            )
            opt.step()
            losses.append(loss_val)
            max_inflight = max(max_inflight, stats.max_inflight_activations)
        q.put({"rank": rank, "losses": losses, "max_inflight": max_inflight})
    finally:
        pp_pg.close()


def test_1f1b_vs_gpipe_activation_reduction_and_parity():
    """Verify GPipe holds O(M)=8 activations on every stage while 1F1B holds O(P-r) with identical losses."""
    baseline_losses, _ = _run_single_rank_baseline(steps=3, global_batch=8)
    rdv_gp = f"pp4_gp_{os.getpid()}_{time.time_ns() % 100000}"
    gp_res = {
        r["rank"]: r
        for r in _spawn_and_join(
            _worker_pp_schedule,
            4,
            lambda r, q: (r, 4, rdv_gp, 8, "gpipe", 2e-3, 3, q),
            expected_msgs=4,
        )
    }
    rdv_1f = f"pp4_1f_{os.getpid()}_{time.time_ns() % 100000}"
    f1b_res = {
        r["rank"]: r
        for r in _spawn_and_join(
            _worker_pp_schedule,
            4,
            lambda r, q: (r, 4, rdv_1f, 8, "1f1b", 2e-3, 3, q),
            expected_msgs=4,
        )
    }
    assert max(abs(a - b) for a, b in zip(gp_res[0]["losses"], baseline_losses)) < 1e-4
    assert max(abs(a - b) for a, b in zip(f1b_res[0]["losses"], gp_res[0]["losses"])) < 1e-5
    # GPipe stores all M=8 microbatch activations simultaneously on every stage
    for r in range(4):
        assert gp_res[r]["max_inflight"] == 8
        assert f1b_res[r]["max_inflight"] == 4 - r
    # Disjoint forward/backward tag namespaces (regression test for M >= 101 collision)
    assert Pipeline1F1BEngine.TAG_BWD - Pipeline1F1BEngine.TAG_FWD >= 1_000_000

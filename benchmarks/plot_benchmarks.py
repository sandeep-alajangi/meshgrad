#!/usr/bin/env python3
"""
Generate publication-grade dark-theme high-DPI matplotlib PNG charts from
real measured benchmarks/results/summary.json.

Every chart explicitly labels the actual benchmark hardware profile
(Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · AVX2/FMA · 15 GiB RAM)
and clearly separates measured local values from analytical scaling models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#30363d",
            "grid.alpha": 0.55,
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
        }
    )


def _fmt_size(b: int) -> str:
    if b >= 1024 * 1024:
        return f"{b // (1024 * 1024)}M"
    return f"{b // 1024}K"


def plot_collectives_and_rhd(data: dict, out_dir: Path, hw_short: str) -> None:
    ar4 = data["allreduce_n4"]
    ar8 = data["allreduce_n8_small_msg"]

    sizes4 = sorted({r["bytes"] for r in ar4})
    by_algo4 = {
        algo: [next(r for r in ar4 if r["algo"] == algo and r["bytes"] == s) for s in sizes4]
        for algo in ("ring", "rabenseifner", "tree")
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)
    fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.16, left=0.07, right=0.97)
    fig.suptitle(
        f"meshgrad miniccl Collectives ({hw_short})",
        fontsize=13.2,
        fontweight="bold",
        color="#f0f6fc",
    )

    # Panel 1: N=4 Bus Bandwidth (GB/s) across message sizes
    x = np.arange(len(sizes4))
    ax1.plot(
        x,
        [r["bus_bw_gbps"] for r in by_algo4["ring"]],
        marker="o",
        linewidth=2.4,
        color="#388bfd",
        label="Ring AllReduce (2(N-1) steps)",
    )
    ax1.plot(
        x,
        [r["bus_bw_gbps"] for r in by_algo4["rabenseifner"]],
        marker="s",
        linewidth=2.4,
        color="#3fb950",
        label="Rabenseifner RHD (2·log₂N steps)",
    )
    ax1.plot(
        x,
        [r["bus_bw_gbps"] for r in by_algo4["tree"]],
        marker="^",
        linewidth=2.2,
        linestyle="--",
        color="#f85149",
        label="Binomial Tree (2·log₂N, non-BW-opt)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([_fmt_size(s) for s in sizes4])
    ax1.set_xlabel("AllReduce Payload Size (bytes)")
    ax1.set_ylabel("Effective Bus Bandwidth (GB/s)")
    ax1.set_title("N=4 Measured Bus BW: 2·(N-1)/N · M / t")
    peak_ring = max(r["bus_bw_gbps"] for r in by_algo4["ring"])
    peak_rhd = max(r["bus_bw_gbps"] for r in by_algo4["rabenseifner"])
    ax1.set_ylim(0.5, max(peak_ring, peak_rhd) * 1.34)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

    ax1.annotate(
        f"Peak Ring: {peak_ring:.2f} GB/s\nPeak RHD:  {peak_rhd:.2f} GB/s",
        xy=(len(sizes4) - 1, peak_ring),
        xytext=(max(0, len(sizes4) - 2.95), max(peak_ring, peak_rhd) * 1.05),
        fontsize=8.8,
        fontweight="bold",
        color="#79c0ff",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#388bfd", alpha=0.92),
    )

    # Panel 2: N=8 Small-Message Latency (Ring vs Rabenseifner RHD vs Tree)
    sizes8 = sorted({r["bytes"] for r in ar8})
    ring8 = [next(r["median_us"] for r in ar8 if r["algo"] == "ring" and r["bytes"] == s) for s in sizes8]
    rhd8 = [next(r["median_us"] for r in ar8 if r["algo"] == "rabenseifner" and r["bytes"] == s) for s in sizes8]
    tree8 = [next(r["median_us"] for r in ar8 if r["algo"] == "tree" and r["bytes"] == s) for s in sizes8]

    x8 = np.arange(len(sizes8))
    w = 0.26
    ax2.bar(x8 - w, ring8, width=w, color="#388bfd", label="Ring (14 steps)")
    ax2.bar(x8, rhd8, width=w, color="#3fb950", label="Rabenseifner RHD (6 steps)")
    ax2.bar(x8 + w, tree8, width=w, color="#d29922", label="Binomial Tree (6 steps)")
    ax2.set_xticks(x8)
    ax2.set_xticklabels([_fmt_size(s) for s in sizes8])
    ax2.set_xlabel("Small-Message Payload Size (N=8 ranks)")
    ax2.set_ylabel("Median AllReduce Latency (µs, lower is better)")
    ax2.set_title("N=8 Small-Message Latency: RHD vs Ring Speedup")
    ax2.set_ylim(0, max(ring8 + tree8) * 1.24)
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.8)

    for i, (tr, th) in enumerate(zip(ring8, rhd8)):
        sp = tr / max(0.1, th)
        ax2.text(
            x8[i],
            max(tr, th) + max(ring8) * 0.03,
            f"{sp:.2f}×",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#56d364",
        )

    fig.savefig(out_dir / "collective_bandwidth_and_rhd.png", dpi=200)
    plt.close(fig)


def plot_moe_and_transports(data: dict, out_dir: Path, hw_short: str) -> None:
    a2a = data["moe_all_to_all_n4"]
    trans = data["transports_n4_ring"]
    ar4 = data["allreduce_n4"]

    unif = [r for r in a2a if r["mode"] == "uniform"]
    zipf = [r for r in a2a if r["mode"] == "zipf_imbalanced"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)
    fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.16, left=0.07, right=0.97)
    fig.suptitle(
        f"MoE All-to-All & Inter-Process Transport Comparison ({hw_short})",
        fontsize=13.2,
        fontweight="bold",
        color="#f0f6fc",
    )

    # Panel 1: MoE All-to-All Uniform vs Zipfian Imbalanced Bus BW
    xu = np.arange(len(unif))
    ax1.plot(
        xu,
        [r["bus_bw_gbps"] for r in unif],
        marker="o",
        linewidth=2.4,
        color="#a371f7",
        label="MoE All-to-All (Uniform Routing)",
    )
    zipf_x = [xu[i] for i, r in enumerate(unif) if any(z["total_bytes_per_rank"] == r["total_bytes_per_rank"] for z in zipf)]
    zipf_bw = [
        next(z["bus_bw_gbps"] for z in zipf if z["total_bytes_per_rank"] == unif[i]["total_bytes_per_rank"])
        for i in zipf_x
    ]
    ax1.plot(
        zipf_x,
        zipf_bw,
        marker="D",
        linewidth=2.2,
        linestyle="--",
        color="#f0883e",
        label="MoE All-to-All-v (Zipfian 50/25/15/10% Skew)",
    )
    ax1.set_xticks(xu)
    ax1.set_xticklabels([_fmt_size(r["total_bytes_per_rank"]) for r in unif])
    ax1.set_xlabel("Total Routed Expert Tokens / Rank (bytes)")
    ax1.set_ylabel("Effective Bus Bandwidth: (N-1)/N · M / t (GB/s)")
    ax1.set_title("N=4 MoE All-to-All & Imbalanced All-to-All-v")
    ax1.set_ylim(1.0, max(r["bus_bw_gbps"] for r in unif) * 1.28)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

    # Panel 2: Transport Comparison (InProcess vs Multi-Process POSIX SHM vs TCP Loopback)
    common_sizes = [64 * 1024, 1024 * 1024, 4 * 1024 * 1024]
    inproc_bw = [
        next(r["bus_bw_gbps"] for r in ar4 if r["algo"] == "ring" and r["bytes"] == s)
        for s in common_sizes
    ]
    shm_bw = [
        next(r["bus_bw_gbps"] for r in trans if r["transport"] == "posix_shm_multiprocess" and r["bytes"] == s)
        for s in common_sizes
    ]
    tcp_bw = [
        next(r["bus_bw_gbps"] for r in trans if r["transport"] == "tcp_loopback" and r["bytes"] == s)
        for s in common_sizes
    ]

    xt = np.arange(len(common_sizes))
    w = 0.25
    b1 = ax2.bar(xt - w, inproc_bw, width=w, color="#388bfd", label="InProcess Arena (4 threads)")
    b2 = ax2.bar(xt, shm_bw, width=w, color="#3fb950", label="POSIX SHM (4 OS processes)")
    b3 = ax2.bar(xt + w, tcp_bw, width=w, color="#f85149", label="TCP Loopback (4 sockets)")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([_fmt_size(s) for s in common_sizes])
    ax2.set_xlabel("Ring-AllReduce Payload Size (N=4)")
    ax2.set_ylabel("Bus Bandwidth (GB/s)")
    ax2.set_title("Transport Backends: InProcess vs POSIX SHM vs TCP")
    ax2.set_ylim(0, max(inproc_bw + shm_bw + tcp_bw) * 1.38)
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.08,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#e6edf3",
            )

    fig.savefig(out_dir / "moe_alltoall_and_transport.png", dpi=200)
    plt.close(fig)


def plot_pipeline_1f1b(data: dict, out_dir: Path, hw_short: str) -> None:
    pp = data["parallel_3d_pytorch"]["pipeline_1f1b_vs_gpipe"]
    ms = [r["num_microbatches"] for r in pp]
    f1b_act = [r["f1b_stage0_max_inflight"] for r in pp]
    gp_act = [r["gpipe_stage0_max_inflight"] for r in pp]
    theo_b = [r["theoretical_bubble_pct"] for r in pp]
    f1b_b = [r["f1b_measured_bubble_pct"] for r in pp]
    gp_b = [r["gpipe_measured_bubble_pct"] for r in pp]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)
    fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.16, left=0.07, right=0.97)
    fig.suptitle(
        f"Real 4-Process PyTorch 1F1B vs GPipe Pipeline Parallelism ({hw_short})",
        fontsize=13.2,
        fontweight="bold",
        color="#f0f6fc",
    )

    x = np.arange(len(ms))
    w = 0.34
    ax1.bar(x - w / 2, gp_act, width=w, color="#f85149", label="GPipe Peak Activations: O(M)")
    ax1.bar(x + w / 2, f1b_act, width=w, color="#3fb950", label="1F1B Peak Activations: O(P - r)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"M={m}" for m in ms])
    ax1.set_xlabel("Microbatches per Step (P = 4 Pipeline Stages)")
    ax1.set_ylabel("Stage 0 Peak In-Flight Activations")
    ax1.set_title("Bounded Activation Memory (Measured PyTorch)")
    ax1.set_ylim(0, max(gp_act) * 1.24)
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.6)

    for i, (g, f) in enumerate(zip(gp_act, f1b_act)):
        ax1.text(
            x[i] - w / 2,
            g + 0.65,
            f"{g}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color="#ffa198",
            fontweight="bold",
        )
        ax1.text(
            x[i] + w / 2 + 0.03,
            f + 0.65,
            f"{f}\n({g / f:.0f}×)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#56d364",
            fontweight="bold",
        )

    ax2.plot(
        x,
        theo_b,
        marker="o",
        linewidth=2.4,
        linestyle="--",
        color="#d29922",
        label="Analytical Formula: (P-1)/(M+P-1)",
    )
    ax2.plot(
        x,
        f1b_b,
        marker="s",
        linewidth=2.4,
        color="#388bfd",
        label="Measured 1F1B Bubble % (PyTorch 4-proc)",
    )
    ax2.plot(
        x,
        gp_b,
        marker="^",
        linewidth=2.0,
        color="#a371f7",
        label="Measured GPipe Bubble % (PyTorch 4-proc)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"M={m}" for m in ms])
    ax2.set_xlabel("Microbatches per Step (P = 4 Pipeline Stages)")
    ax2.set_ylabel("Pipeline Bubble Fraction (%)")
    ax2.set_title("Measured vs Analytical Pipeline Bubble %")
    ax2.set_ylim(0, max(max(f1b_b), max(gp_b), max(theo_b)) * 1.28)
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

    fig.savefig(out_dir / "pipeline_1f1b_vs_gpipe.png", dpi=200)
    plt.close(fig)


def plot_checkpoint_and_ettr(data: dict, out_dir: Path, hw_short: str) -> None:
    ckpt = data["async_checkpointer"]
    sweep = ckpt["payload_sweep"]
    ettr_block = ckpt["analytical_cluster_ettr"]
    ettr_sweep = ettr_block["sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)
    fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.16, left=0.07, right=0.97)
    fig.suptitle(
        f"Double-Buffered Async Checkpointer ({hw_short}) & Analytical ETTR",
        fontsize=13.0,
        fontweight="bold",
        color="#f0f6fc",
    )

    # Panel 1: Sync vs Async foreground stall (ms) + SDC verify overhead
    x = np.arange(len(sweep))
    w = 0.26
    sync_ms = [r["sync_stall_ms"] for r in sweep]
    async_ms = [r["async_stall_ms"] for r in sweep]
    verify_ms = [r["load_verify_ms"] for r in sweep]

    ax1.bar(x - w, sync_ms, width=w, color="#f85149", label="Sync Save Stall (Hash+Write+fsync)")
    ax1.bar(x, async_ms, width=w, color="#3fb950", label="Async Double-Buf Stall (RAM memcpy)")
    ax1.bar(x + w, verify_ms, width=w, color="#388bfd", label="Load + CRC32 + SHA-256 SDC Verify")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['bytes'] // (1024 * 1024)} MiB" for r in sweep])
    ax1.set_xlabel("Checkpoint Shard Size (fsync=true)")
    ax1.set_ylabel("Latency (ms, log scale)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.12, max(sync_ms) * 5.0)
    ax1.set_title("Measured Stall Reduction & SDC Verification")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.3)

    for i, r in enumerate(sweep):
        ax1.text(
            x[i],
            r["sync_stall_ms"] * 1.22,
            f"{r['stall_speedup_x']:.1f}×",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#56d364",
        )

    # Panel 2: Analytical Young-Daly ETTR % across 64..4,096 GPUs
    xg = np.arange(len(ettr_sweep))
    ax2.plot(
        xg,
        [r["async_ettr_pct"] for r in ettr_sweep],
        marker="o",
        linewidth=2.6,
        color="#3fb950",
        label=f"Async Checkpointer ({ettr_block['async_stall_sec']:.2f}s stall)",
    )
    ax2.plot(
        xg,
        [r["sync_ettr_pct"] for r in ettr_sweep],
        marker="s",
        linewidth=2.4,
        linestyle="--",
        color="#f85149",
        label=f"Sync Checkpointer ({ettr_block['sync_stall_sec']:.0f}s stall)",
    )
    ax2.fill_between(
        xg,
        [r["sync_ettr_pct"] for r in ettr_sweep],
        [r["async_ettr_pct"] for r in ettr_sweep],
        color="#3fb950",
        alpha=0.14,
    )
    ax2.set_xticks(xg)
    ax2.set_xticklabels([f"{r['num_gpus']}" for r in ettr_sweep])
    ax2.set_xlabel("Cluster Scale (GPUs, 1,000h/GPU MTBF, 120s restart)")
    ax2.set_ylabel("Effective Training Time Ratio (ETTR %)")
    ax2.set_title("Analytical Young-Daly ETTR Scaling (Model)")
    ax2.set_ylim(50, 104)
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="lower left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.6)

    for i, dy in ((2, -5.5), (4, -8.5)):
        r = ettr_sweep[i]
        delta = r["async_ettr_pct"] - r["sync_ettr_pct"]
        ax2.annotate(
            f"+{delta:.1f} pp",
            xy=(xg[i], r["async_ettr_pct"]),
            xytext=(xg[i] - 0.12, r["async_ettr_pct"] + dy),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#56d364",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.88),
            arrowprops=dict(arrowstyle="->", color="#56d364", lw=1.2),
        )

    fig.savefig(out_dir / "async_checkpoint_and_ettr.png", dpi=200)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary_path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else repo_root / "benchmarks" / "results" / "summary.json"
    )
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else repo_root / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(summary_path.read_text())
    hw_short = "Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM"

    configure_style()
    plot_collectives_and_rhd(data, out_dir, hw_short)
    plot_moe_and_transports(data, out_dir, hw_short)
    plot_pipeline_1f1b(data, out_dir, hw_short)
    plot_checkpoint_and_ettr(data, out_dir, hw_short)
    print(f"Generated 4 publication-grade PNG charts in {out_dir}")


if __name__ == "__main__":
    main()

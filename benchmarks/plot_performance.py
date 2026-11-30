"""Generate ``benchmarks/performance.png`` comparing M4 CPU vs. M4 GPU docking performance."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

# Avoid Matplotlib warning when ~/.matplotlib is not writable
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-vina-metal")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BENCH_DIR / "performance.png"

# Measured on Apple M4 (10 CPU cores, 32 GB Unified Memory, macOS 26.7.3)
# against conda-forge CPU AutoDock Vina 1.2.7 (exhaustiveness=8, 20x20x20 A box, n_poses=3).
DEFAULT_COUNTS: list[int] = [10, 50, 100, 500, 2100]
DEFAULT_CPU_10C_S: list[float] = [46.21, 390.50, 518.09, 2590.45, 10879.89]
DEFAULT_GPU_BFGS_S: list[float] = [3.98, 18.88, 25.06, 78.84, 252.82]
DEFAULT_GPU_RILC_S: list[float] = [2.03, 7.72, 12.62, 37.80, 121.89]


def _fmt_short_time(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s" if seconds < 10.0 else f"{seconds:.0f}s"
    if seconds < 3600.0:
        mins = int(seconds // 60)
        rem = int(round(seconds - 60 * mins))
        if rem == 60:
            mins += 1
            rem = 0
        return f"{mins}m {rem:02d}s"
    return f"{seconds / 3600.0:.2f}h"


def plot_performance_chart(
    counts: Sequence[int] = DEFAULT_COUNTS,
    cpu_10c_s: Sequence[float] = DEFAULT_CPU_10C_S,
    gpu_bfgs_s: Sequence[float] = DEFAULT_GPU_BFGS_S,
    gpu_rilc_s: Sequence[float] = DEFAULT_GPU_RILC_S,
    out_path: Path | str = DEFAULT_OUT,
    subtitle: str = "Apple M4 (10-Core Parallel CPU vs. 10-Core Metal GPU)",
) -> Path:
    """Render and save the grouped ``Docking Performance`` bar chart."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(counts)
    x = np.arange(n, dtype=np.float64)
    width = 0.255

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["SF Pro Display", "Helvetica Neue", "DejaVu Sans"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=(10.8, 6.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    color_cpu = "#64748B"
    color_bfgs = "#2563EB"
    color_rilc = "#0D9488"

    bars_cpu = ax.bar(
        x - width,
        cpu_10c_s,
        width=width * 0.92,
        label="M4 CPU (10 parallel cores)",
        color=color_cpu,
        edgecolor="#475569",
        linewidth=0.6,
        zorder=3,
    )
    bars_bfgs = ax.bar(
        x,
        gpu_bfgs_s,
        width=width * 0.92,
        label="M4 GPU — vina-metal (bfgs)",
        color=color_bfgs,
        edgecolor="#1D4ED8",
        linewidth=0.6,
        zorder=3,
    )
    bars_rilc = ax.bar(
        x + width,
        gpu_rilc_s,
        width=width * 0.92,
        label="M4 GPU — vina-metal (rilc-bfgs)",
        color=color_rilc,
        edgecolor="#0F766E",
        linewidth=0.6,
        zorder=3,
    )

    ax.set_yscale("log")
    ymax = max(max(cpu_10c_s) * 4.5, 36000.0)
    ax.set_ylim(1.0, ymax)

    # Human-readable log-scale time ticks
    tick_vals = [1, 10, 60, 600, 3600, 14400]
    tick_labels = ["1 s", "10 s", "1 min", "10 min", "1 hr", "4 hr"]
    ax.set_yticks(tick_vals)
    ax.set_yticklabels(tick_labels, fontsize=10, color="#334155")
    ax.minorticks_off()

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:,}" for c in counts], fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_xlabel("Number of Molecules", fontsize=11.5, fontweight="bold", color="#1E293B", labelpad=10)
    ax.set_ylabel("Docking Time (log scale)", fontsize=11.5, fontweight="bold", color="#1E293B", labelpad=10)

    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate CPU bars with time
    lbl_bbox = {"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.9, "alpha": 0.85}
    for bar, t_cpu in zip(bars_cpu, cpu_10c_s, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            t_cpu * 1.13,
            _fmt_short_time(t_cpu),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#475569",
            bbox=lbl_bbox,
            zorder=5,
        )

    # Annotate GPU bars with bold X speedup + time
    for bar, t_gpu, t_cpu in zip(bars_bfgs, gpu_bfgs_s, cpu_10c_s, strict=True):
        speedup = t_cpu / t_gpu
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            t_gpu * 1.13,
            f"{speedup:.1f}×\n{_fmt_short_time(t_gpu)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1D4ED8",
            linespacing=1.18,
            bbox=lbl_bbox,
            zorder=5,
        )

    for bar, t_gpu, t_cpu in zip(bars_rilc, gpu_rilc_s, cpu_10c_s, strict=True):
        speedup = t_cpu / t_gpu
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            t_gpu * 1.13,
            f"{speedup:.1f}×\n{_fmt_short_time(t_gpu)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F766E",
            linespacing=1.18,
            bbox=lbl_bbox,
            zorder=5,
        )

    ax.set_title("Docking Performance", fontsize=16, fontweight="bold", color="#0F172A", pad=24, loc="left")
    ax.text(
        0.0,
        1.022,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.8,
        color="#475569",
        va="bottom",
    )

    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=9.5,
        borderpad=0.6,
    )

    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.98))
    fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


if __name__ == "__main__":
    saved = plot_performance_chart()
    print(f"Saved {saved}")

"""Generate the combined Track 1 end-to-end speedup and quality-retention summary figure.

Inputs:
    results/metrics/step7_track1_summary.json, results/metrics/step7b_window_stride_summary.json.
Outputs:
    results/figures/step7_track1_overall_summary.png.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP_ROOT)
import utils


def main():
    """Load Track 1A/1B JSON summaries and plot the 2-panel speedup and quality scorecard."""
    cfg = utils.load_config()
    metrics_dir = cfg["paths"]["metrics_dir"]
    figures_dir = cfg["paths"]["figures_dir"]

    with open(os.path.join(metrics_dir, "step7_track1_summary.json")) as f:
        s7a = json.load(f)["summary"]
    with open(os.path.join(metrics_dir, "step7b_window_stride_summary.json")) as f:
        s7b = json.load(f)["summary"]

    # Load metrics
    ddim50_7a = next(r for r in s7a if r["solver"] == "ddim" and r["n_steps"] == 50)
    dpm15_7a = next(r for r in s7a if r["solver"] == "dpm_solver_pp_2m" and r["n_steps"] == 15)
    dpm5_7a = next(r for r in s7a if r["solver"] == "dpm_solver_pp_2m" and r["n_steps"] == 5)

    base_5s = next(r for r in s7b if r["config_tag"] == "ddim_50" and r["stride_frames"] == 15)
    solver_only_5s = next(r for r in s7b if r["config_tag"] == "dpm_15" and r["stride_frames"] == 15)
    rec_5s = next(r for r in s7b if r["config_tag"] == "dpm_15" and r["stride_frames"] == 50)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel A: 5.0 s continuous walk runtime
    stages = [
        "Paper Default\n50-DDIM\nΔt = 0.15 s (25 wins)",
        "+ Faster Solver\n15-DPM++(2M)\nΔt = 0.15 s (25 wins)",
        "+ Optimal Stride\n15-DPM++(2M)\nΔt = 0.50 s (8 wins)",
    ]
    times = [
        base_5s["total_gpu_ms_mean"],
        solver_only_5s["total_gpu_ms_mean"],
        rec_5s["total_gpu_ms_mean"],
    ]
    colors = ["#4c72b0", "#dd8452", "#2ca02c"]
    bars = axes[0].bar(stages, times, color=colors, width=0.55, edgecolor="black", lw=0.8)
    for bar, t in zip(bars, times):
        speedup = times[0] / t
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, t + 12,
            f"{t:.1f} ms\n({speedup:.1f}× faster)",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
        )
    axes[0].set_ylim(0, max(times) * 1.22)
    axes[0].set_ylabel("Total GPU Time for 5.0 s Continuous Walk (ms)")
    axes[0].set_title("A. Stacked Real-Time Speedup (RTX 5070 Ti)", fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Panel B: relative metrics vs. paper default
    metrics_labels = [
        "Single-Window\nLatency (ms)\n[Target <50]",
        "Knee RMSE\n(deg, 60 trials)\n[Limit <5.0°]",
        "vGRF MAE\n(% BW, 60 trials)\n[MDC <10.2%]",
        "Max Seam Jump\n(deg, 5 s walk)\n[Lower = Smoother]",
    ]
    before_vals = [
        ddim50_7a["total_ms_mean"],
        ddim50_7a["knee_rmse_mean"],
        ddim50_7a["vgrf_mae_mean"],
        base_5s["max_frame_jump_mean"],
    ]
    after_vals = [
        dpm15_7a["total_ms_mean"],
        dpm15_7a["knee_rmse_mean"],
        dpm15_7a["vgrf_mae_mean"],
        rec_5s["max_frame_jump_mean"],
    ]

    # Normalize to paper default = 100%
    before_pct = [100.0] * 4
    after_pct = [a / b * 100.0 for a, b in zip(after_vals, before_vals)]

    x = np.arange(len(metrics_labels))
    w = 0.35
    b1 = axes[1].bar(x - w / 2, before_pct, w, color="#4c72b0", alpha=0.88, edgecolor="black", lw=0.7, label="Paper Default (50-DDIM, 0.15 s)")
    b2 = axes[1].bar(x + w / 2, after_pct, w, color="#2ca02c", alpha=0.88, edgecolor="black", lw=0.7, label="Recommended (15-DPM++, 0.50 s)")

    units = ["ms", "°", "%", "°"]
    for i, (r1, r2) in enumerate(zip(b1, b2)):
        axes[1].text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 2, f"{before_vals[i]:.1f}{units[i]}",
                     ha="center", va="bottom", fontsize=8.5, color="#2b4570", fontweight="bold")
        axes[1].text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 2, f"{after_vals[i]:.1f}{units[i]}",
                     ha="center", va="bottom", fontsize=8.5, color="#1a6b1a", fontweight="bold")

    axes[1].axhline(100.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    axes[1].set_ylim(0, 128)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_labels, fontsize=8.5)
    axes[1].set_ylabel("Relative to Paper Default (%)")
    axes[1].set_title("B. Before vs. After Quality Retention Scorecard", fontweight="bold")
    axes[1].legend(fontsize=8.5, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"Track 1 Overall Summary: 7.6× Faster Continuous Inference, −68% Window Latency (Ultra-Fast Force-Only: 5-DPM++ = {dpm5_7a['total_ms_mean']:.1f} ms)",
        fontsize=11, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = os.path.join(figures_dir, "step7_track1_overall_summary.png")
    plt.savefig(fig_path, dpi=150)
    print(f"Saved Track 1 summary figure: {fig_path}")


if __name__ == "__main__":
    main()

# src/cli/visualization.py
"""Visualization: how RPS changes with temperature scaling."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pathlib import Path

from src.evaluation.losses import ranked_probability_score
from src.evaluation.stats import softmax
from src.figures.styles import apply_neurips_style, save_figure, get_color_palette


def _make_examples() -> list[dict]:
    """Hand-crafted examples that illustrate different calibration scenarios."""
    K = 10  # labels 1..10

    def one_hot(k: int) -> np.ndarray:
        t = np.zeros(K)
        t[k] = 1.0
        return t

    examples = []

    # 1. Confident and correct — model peaks at 3, true label is 3
    logits = np.zeros(K)
    logits[2] = 4.0  # strong peak at index 2 (label 3)
    examples.append({
        "name": "Confident & correct (true=3)",
        "logits": logits,
        "target": one_hot(2),
    })

    # 2. Confident but wrong — model peaks at 8, true label is 3
    logits = np.zeros(K)
    logits[7] = 4.0  # strong peak at index 7 (label 8)
    examples.append({
        "name": "Confident & wrong (pred=8, true=3)",
        "logits": logits,
        "target": one_hot(2),
    })

    # 3. Uncertain / flat — model has no strong preference, true=5
    logits = np.random.default_rng(42).normal(0, 0.3, K)
    examples.append({
        "name": "Uncertain / near-uniform (true=5)",
        "logits": logits,
        "target": one_hot(4),
    })

    # 4. Close but slightly off — model peaks at 6, true=5
    logits = np.zeros(K)
    logits[5] = 3.0  # peak at 6
    logits[4] = 2.0  # some mass at 5
    logits[6] = 1.5  # some mass at 7
    examples.append({
        "name": "Close miss (pred=6, true=5)",
        "logits": logits,
        "target": one_hot(4),
    })

    # 5. Bimodal logits — two peaks at 2 and 8, true=5
    logits = np.zeros(K)
    logits[1] = 3.0
    logits[7] = 3.0
    examples.append({
        "name": "Bimodal (peaks at 2,8; true=5)",
        "logits": logits,
        "target": one_hot(4),
    })

    # 6. Near miss — model peaks at 6 with spread, true=7
    logits = np.zeros(K)
    logits[5] = 3.5
    logits[6] = 2.0
    examples.append({
        "name": "Near miss (pred≈6, true=7)",
        "logits": logits,
        "target": one_hot(6),
    })

    return examples


def plot_rps_vs_tau(examples: list[dict] | None = None) -> Figure:
    """Plot RPS as a function of temperature for each example.

    Left: RPS(tau) curves. Right: predicted distributions at tau=0.5, 1.0, 3.0.
    """
    apply_neurips_style()

    if examples is None:
        examples = _make_examples()

    taus = np.concatenate([
        np.linspace(0.1, 1.0, 50),
        np.linspace(1.0, 10.0, 50),
    ])
    taus = np.unique(taus)

    n = len(examples)
    colors = get_color_palette(n)

    fig, axes = plt.subplots(
        n, 4,
        figsize=(20, 3.2 * n),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [3, 1, 1, 1]},
    )
    if n == 1:
        axes = axes[np.newaxis, :]

    snapshot_taus = [0.5, 1.0, 3.0]
    K = len(examples[0]["logits"])
    labels = np.arange(1, K + 1)

    for i, ex in enumerate(examples):
        logits = ex["logits"]
        target = ex["target"]
        color = colors[i]

        # Compute RPS curve
        rps_values = []
        for tau in taus:
            pred = softmax(logits, tau)
            rps = ranked_probability_score(pred, target)
            rps_values.append(rps)

        # Find optimal tau
        best_idx = np.argmin(rps_values)
        best_tau = taus[best_idx]
        best_rps = rps_values[best_idx]

        # Left panel: RPS vs tau
        ax_curve = axes[i, 0]
        ax_curve.plot(taus, rps_values, color=color, linewidth=2)
        ax_curve.axvline(1.0, color="gray", linestyle=":", linewidth=1, alpha=0.5)
        ax_curve.plot(best_tau, best_rps, "o", color="red", markersize=8, zorder=5)
        ax_curve.annotate(
            f"τ*={best_tau:.2f}\nRPS={best_rps:.3f}",
            (best_tau, best_rps),
            textcoords="offset points", xytext=(12, -5),
            fontsize=9, color="red",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="red"),
        )
        ax_curve.set_xlabel("Temperature (τ)", fontsize=11)
        ax_curve.set_ylabel("RPS ↓", fontsize=11)
        ax_curve.set_title(ex["name"], fontsize=12, fontweight="bold")
        ax_curve.set_xlim(0, 10)
        ax_curve.tick_params(labelsize=10)

        # Right panels: distribution snapshots
        for j, snap_tau in enumerate(snapshot_taus):
            ax_snap = axes[i, j + 1]
            pred = softmax(logits, snap_tau)
            rps = ranked_probability_score(pred, target)

            ax_snap.bar(labels, pred, alpha=0.7, color=color, width=0.7, label="Pred")
            ax_snap.step(
                np.concatenate([[0.5], labels + 0.5]),
                np.concatenate([[0], target]),
                where="pre", color="black", linewidth=1.5, linestyle="--", label="Target",
            )
            ax_snap.set_title(f"τ={snap_tau}  RPS={rps:.3f}", fontsize=10)
            ax_snap.set_xlim(0.5, K + 0.5)
            ax_snap.set_ylim(0, max(pred.max(), target.max()) * 1.3)
            ax_snap.set_xticks(labels)
            ax_snap.tick_params(labelsize=8)
            if j == 0:
                ax_snap.set_ylabel("Probability", fontsize=9)
            if i == 0 and j == 0:
                ax_snap.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "How RPS Changes with Temperature Scaling",
        fontsize=16, fontweight="bold", y=1.01,
    )
    return fig


def cmd_visualization(args):
    """Generate RPS-vs-temperature visualization."""
    output_dir = Path(args.output_dir) if args.output_dir else Path("output/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plot_rps_vs_tau()
    paths = save_figure(fig, output_dir / "rps_vs_temperature")
    plt.close(fig)

    from src.core.logger import get_logger
    logger = get_logger(__name__)
    for p in paths:
        logger.info(f"Saved: {p}")

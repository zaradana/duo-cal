# src/figures/reliability.py
"""Figure 4: Reliability diagram — filled bar plot per model with ECE/ACE/SCE."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.analysis.reliability_binning import bin_reliability
from src.figures.styles import apply_neurips_style, SINGLE_COL

# Consistent colors across all models
_CALIBRATED_COLOR = "#1f77b4"   # blue
_UNCALIBRATED_COLOR = "#1f77b4"  # same blue, hatched


def plot_reliability_diagram(
    binned_data: dict[str, dict[str, list[float]]],
    uncalibrated_data: dict[str, dict[str, list[float]]] | None = None,
    calibration_scores: dict[str, dict[str, float]] | None = None,
    uncalibrated_scores: dict[str, dict[str, float]] | None = None,
    title: str = "Reliability Diagram",
    show_title: bool = True,
) -> Figure:
    """Plot reliability diagram with one subplot per model.

    Follows the visual conventions of Pearce et al. (calibration-toolbox):
    left-edge-aligned bars, hatched red gap overlay, diagonal on top.

    Args:
        binned_data: {model: {bin_centers, empirical_freq, counts}} — calibrated.
        uncalibrated_data: Same structure for uncalibrated predictions.
        calibration_scores: {model: {ece, ace, sce}} for calibrated predictions.
        uncalibrated_scores: {model: {ece, ace, sce}} for uncalibrated predictions.
        title: Overall figure title.
    """
    apply_neurips_style()
    models = list(binned_data.keys())
    n_models = len(models)
    if n_models == 0:
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    ncols = min(n_models, 3)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(SINGLE_COL * ncols, SINGLE_COL * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    for idx, model in enumerate(models):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        data = binned_data[model]
        centers = np.array(data["bin_centers"])
        mean_confs = np.array(data.get("mean_confidences", data["bin_centers"]))
        freqs = np.array(data["empirical_freq"])
        counts = np.array(data["counts"])
        n_bins = len(centers)
        delta = 1.0 / n_bins
        bin_lowers = centers - delta / 2

        # Calibrated bars — left-edge-aligned, full bin width
        ax.bar(
            bin_lowers, freqs, width=delta, align="edge",
            color="steelblue", alpha=0.8, edgecolor="black", linewidth=0.5,
            label="Calibrated", zorder=5,
        )

        # Gap overlay — hatched red, only for non-empty bins
        for i in range(n_bins):
            if counts[i] == 0:
                continue
            acc = freqs[i]
            conf = mean_confs[i]
            gap = abs(acc - conf)
            if gap > 0:
                bottom = min(acc, conf)
                ax.bar(
                    bin_lowers[i], gap, width=delta, bottom=bottom, align="edge",
                    edgecolor="red", color="mistyrose", alpha=0.7,
                    linewidth=1.5, hatch="//", zorder=10,
                )

        # Perfect calibration diagonal — on top of everything
        ax.plot([0, 1], [0, 1], "--", color="tab:grey", linewidth=2,
                label="Perfect", zorder=15)

        # Bin count labels — inside the bar (white text) if bar is tall enough,
        # otherwise above the bar (black text)
        for i in range(n_bins):
            if counts[i] == 0:
                continue
            bar_height = freqs[i]
            label = str(int(counts[i]))
            if bar_height >= 0.08:
                # Inside the bar, near the top
                ax.text(
                    bin_lowers[i] + delta / 2, bar_height - 0.02, label,
                    ha="center", va="top", fontsize=14, color="black",
                    fontweight="bold", zorder=20,
                )
            else:
                # Above the bar
                bar_top = max(freqs[i], mean_confs[i])
                y = min(bar_top + 0.01, 0.97)
                ax.text(
                    bin_lowers[i] + delta / 2, y, label,
                    ha="center", va="bottom", fontsize=14, color="black",
                    fontweight="bold", zorder=20,
                )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(model, fontsize=20, fontweight="bold")
        ax.set_xlabel("Confidence", fontsize=18)
        ax.set_ylabel("Accuracy", fontsize=18)
        ax.tick_params(labelsize=16)

        ax.legend(loc="upper left", fontsize=15)

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    if show_title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


def _load_calibration_scores(
    run_dir: Path, objective: str, learning_mode: str | None = None,
) -> dict[str, dict[str, float]]:
    """Load ECE/ACE/SCE from metrics.json for a given calibration objective."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return {}

    model_metrics = json.loads(metrics_path.read_text())
    scores: dict[str, dict[str, float]] = {}

    from src.figures.styles import metrics_lookup as _ml

    for model_name, rows in model_metrics.items():
        row = _ml(rows, objective, learning_mode)
        if row is None:
            continue
        entry = {}
        for key in ("ece", "ace", "sce"):
            val = row.get(key)
            if val is not None:
                entry[key] = val
        if entry:
            scores[model_name] = entry

    return scores


def plot_reliability_from_run(
    run_dir: Path,
    objective: str = "rps",
    n_bins: int = 10,
    learning_mode: str | None = None,
    title: str | None = None,
    show_title: bool = True,
) -> Figure:
    """Plot reliability diagram directly from a run directory."""
    predictions_path = run_dir / "predictions.jsonl"
    binned = bin_reliability(predictions_path, objective=objective, n_bins=n_bins, learning_mode=learning_mode)

    # Load uncalibrated binned data for comparison
    uncalibrated = bin_reliability(predictions_path, objective="uncalibrated", n_bins=n_bins, learning_mode=learning_mode)

    cal_scores = _load_calibration_scores(run_dir, objective, learning_mode=learning_mode)
    uncal_scores = _load_calibration_scores(run_dir, "uncalibrated", learning_mode=learning_mode)
    return plot_reliability_diagram(
        binned,
        uncalibrated_data=uncalibrated if uncalibrated else None,
        calibration_scores=cal_scores,
        uncalibrated_scores=uncal_scores if uncal_scores else None,
        title=title or f"Reliability Diagram ({objective.upper()})",
        show_title=show_title,
    )

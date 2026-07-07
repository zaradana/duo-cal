"""Figure 3: Model leaderboard — grouped bar chart of key metrics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, DOUBLE_COL


_LOWER_IS_BETTER = {"mae", "rmse", "rps", "wasserstein_1", "ece", "sce", "ace", "soft_nll"}


def select_best_objective(
    model_metrics: dict[str, dict[str, dict]],
    rank_metric: str = "rps",
) -> dict[str, dict]:
    """Select the best calibration objective per model."""
    lower = rank_metric in _LOWER_IS_BETTER
    result = {}
    for model, objectives in model_metrics.items():
        best_obj = None
        best_val = None
        for obj_name, obj_vals in objectives.items():
            if obj_name in ("greedy", "uncalibrated"):
                continue
            val = obj_vals.get(rank_metric)
            if val is None:
                continue
            if best_val is None or (lower and val < best_val) or (not lower and val > best_val):
                best_val = val
                best_obj = obj_name
        if best_obj is not None:
            row = dict(objectives[best_obj])
            row["objective"] = best_obj
            result[model] = row
    return result


def plot_leaderboard(
    model_metrics: dict[str, dict[str, dict]],
    metrics: list[str] = ("rps", "mae", "ece", "unimodality"),
    rank_metric: str | None = None,
    title: str = "Model Leaderboard",
) -> Figure:
    """Plot grouped bar chart with one panel per metric."""
    apply_neurips_style()
    if rank_metric is None:
        rank_metric = metrics[0]

    best = select_best_objective(model_metrics, rank_metric=rank_metric)
    models = list(best.keys())
    n_metrics = len(metrics)
    colors = get_color_palette(len(models))

    fig, axes = plt.subplots(1, n_metrics, figsize=(DOUBLE_COL, 3.5))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        values = [best[m].get(metric, 0) for m in models]

        x = np.arange(len(models))
        bars = ax.bar(x, values, color=colors, edgecolor="white", width=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha="right")
        ax.set_title(metric.upper().replace("_", "-"))
        lower = metric in _LOWER_IS_BETTER
        ax.set_ylabel(f"{metric} ({'↓' if lower else '↑'})")

    fig.suptitle(title, fontsize=12)

    return fig


def plot_leaderboard_for_row(
    model_metrics: dict[str, dict[str, dict]],
    row_key: str,
    metrics: list[str] = ("rps", "mae", "ece", "unimodality"),
    title: str = "Model Leaderboard",
    learning_mode: str | None = None,
) -> Figure:
    """Plot leaderboard for a specific calibration row (e.g. 'temperature/rps')."""
    apply_neurips_style()

    # Extract the specific row for each model
    from src.figures.styles import metrics_lookup
    row_data: dict[str, dict] = {}
    for model, objectives in model_metrics.items():
        row = metrics_lookup(objectives, row_key, learning_mode)
        if row is not None:
            row_data[model] = row

    if not row_data:
        fig, ax = plt.subplots()
        ax.set_title(f"{title}\n(no data for {row_key})")
        return fig

    # Look up uncalibrated baseline for the matching learning mode
    uncal_data: dict[str, dict] = {}
    is_calibrated = row_key not in ("greedy", "uncalibrated")
    if is_calibrated:
        uncal_mode = learning_mode  # "zero" or "few" — match the calibrated row
        for model, objectives in model_metrics.items():
            uncal_row = metrics_lookup(objectives, "uncalibrated", uncal_mode)
            if uncal_row is not None:
                uncal_data[model] = uncal_row

    models = list(row_data.keys())
    n_metrics = len(metrics)
    colors = get_color_palette(len(models))

    fig, axes = plt.subplots(1, n_metrics, figsize=(DOUBLE_COL, 3.5))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        values = [row_data[m].get(metric, 0) for m in models]

        x = np.arange(len(models))
        ax.bar(x, values, color=colors, edgecolor="white", width=0.6)

        # Overlay uncalibrated baseline as dashed horizontal lines
        if uncal_data:
            for i, m in enumerate(models):
                if m in uncal_data:
                    uncal_val = uncal_data[m].get(metric)
                    if uncal_val is not None:
                        ax.hlines(
                            uncal_val, i - 0.35, i + 0.35,
                            colors="black", linestyles="dashed", linewidth=1,
                        )
            # Add legend entry once
            ax.plot([], [], color="black", linestyle="dashed", linewidth=1, label="uncalibrated")
            ax.legend(fontsize=7, loc="best")

        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha="right")
        ax.set_title(metric.upper().replace("_", "-"))
        lower = metric in _LOWER_IS_BETTER
        ax.set_ylabel(f"{metric} ({'↓' if lower else '↑'})")

    fig.suptitle(title, fontsize=12)
    return fig


def plot_leaderboard_from_run(
    run_dir: Path,
    metrics: list[str] = ("rps", "mae", "ece", "unimodality"),
    rank_metric: str | None = None,
    title: str | None = None,
) -> Figure:
    """Plot leaderboard from a run directory's metrics.json."""
    metrics_path = run_dir / "metrics.json"
    model_metrics = json.loads(metrics_path.read_text())
    return plot_leaderboard(
        model_metrics,
        metrics=metrics,
        rank_metric=rank_metric,
        title=title or f"Model Leaderboard — {run_dir.name}",
    )

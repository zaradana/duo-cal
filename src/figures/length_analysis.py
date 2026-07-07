# src/figures/length_analysis.py
"""Length-analysis figures: MAE, agreement, confidence, and heatmap by bin."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette

BIN_ORDER = ["Short", "Medium", "Long"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _bin_values(model_data: dict[str, dict[str, float]], metric: str) -> list[float | None]:
    """Return values for each bin in BIN_ORDER; None when absent."""
    return [model_data.get(b, {}).get(metric) for b in BIN_ORDER]


def _x_positions(n_models: int, n_bins: int, bar_width: float) -> list[np.ndarray]:
    """Return x-position arrays for grouped bars (one array per model)."""
    base = np.arange(n_bins, dtype=float)
    total_width = n_models * bar_width
    offsets = np.linspace(-total_width / 2 + bar_width / 2, total_width / 2 - bar_width / 2, n_models)
    return [base + o for o in offsets]


# ---------------------------------------------------------------------------
# Public figure functions
# ---------------------------------------------------------------------------

def plot_length_mae(
    data: dict[str, dict[str, dict[str, float]]],
    title: str = "",
) -> Figure:
    """One subplot per model showing MAE per length bin (Short/Medium/Long).

    Args:
        data: {model: {bin_label: {mae, ...}}}
        title: Figure suptitle.

    Returns:
        matplotlib Figure.
    """
    apply_neurips_style()
    models = list(data.keys())
    n_models = len(models)

    if n_models == 0:
        fig, _ = plt.subplots(figsize=(5.5, 3.5))
        if title:
            fig.suptitle(title, fontsize=18, fontweight="bold")
        return fig

    ncols = min(n_models, 3)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(max(10, 5 * ncols), 4 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    colors = get_color_palette(n_models)

    for idx, model in enumerate(models):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        model_data = data[model]
        values = _bin_values(model_data, "mae")
        x = np.arange(len(BIN_ORDER))
        heights = [v if v is not None else 0.0 for v in values]
        ax.bar(x, heights, color=colors[idx], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_ORDER, fontsize=13)
        ax.set_ylabel("MAE", fontsize=14)
        ax.set_title(model, fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=13)

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


_METRIC_LABELS = {
    "kappa": "Cohen's κ (weighted)",
    "spearman_rho": "Spearman ρ",
    "alpha": "Krippendorff's α",
}


def plot_length_agreement(
    agreement_data: dict[str, dict[str, dict[str, float | None]]],
    metric: str = "kappa",
    title: str = "",
) -> Figure:
    """One subplot per model showing a per-bin agreement metric.

    agreement_data: {model: {bin: {kappa: v, spearman_rho: v, alpha: v}},
                     "expert_expert": {bin: {kappa: v, ...}}}
    metric: which agreement metric to plot ("kappa", "spearman_rho", "alpha").
    Expert-expert baseline drawn as dashed horizontal line per bin in each subplot.
    """
    apply_neurips_style()
    models = [m for m in agreement_data if m != "expert_expert"]
    n_models = len(models)

    if n_models == 0:
        fig, _ = plt.subplots(figsize=(5.5, 3.5))
        if title:
            fig.suptitle(title, fontsize=18)
        return fig

    ncols = min(n_models, 3)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(max(10, 5 * ncols), 4 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    ee = agreement_data.get("expert_expert", {})
    colors = get_color_palette(n_models)
    x = np.arange(len(BIN_ORDER))
    ylabel = _METRIC_LABELS.get(metric, metric)

    for idx, model in enumerate(models):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        vals = [agreement_data[model].get(b, {}).get(metric) for b in BIN_ORDER]
        heights = [v if v is not None else 0.0 for v in vals]
        ax.bar(x, heights, color=colors[idx], alpha=0.85, edgecolor="white", linewidth=0.5)
        for bin_idx, bin_label in enumerate(BIN_ORDER):
            ee_val = ee.get(bin_label, {}).get(metric)
            if ee_val is not None:
                ax.hlines(
                    ee_val, xmin=bin_idx - 0.45, xmax=bin_idx + 0.45,
                    colors="black", linestyles="dashed", linewidth=1.5,
                    label="Expert–Expert" if bin_idx == 0 else "_nolegend_",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_ORDER, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title(model, fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=13)
        if any(ee.get(b, {}).get(metric) is not None for b in BIN_ORDER):
            ax.legend(fontsize=11)

    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


def _plot_length_metric(
    data: dict[str, dict[str, dict[str, float]]],
    metric_key: str,
    ylabel: str,
    title: str = "",
) -> Figure:
    """One subplot per model showing a single metric per length bin."""
    apply_neurips_style()
    models = list(data.keys())
    n_models = len(models)

    if n_models == 0:
        fig, _ = plt.subplots(figsize=(5.5, 3.5))
        if title:
            fig.suptitle(title, fontsize=18)
        return fig

    ncols = min(n_models, 3)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(max(10, 5 * ncols), 4 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    colors = get_color_palette(n_models)
    n_bins = len(BIN_ORDER)
    x = np.arange(n_bins, dtype=float)

    for idx, model in enumerate(models):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        model_data = data[model]

        vals = _bin_values(model_data, metric_key)
        heights = [v if v is not None else 0.0 for v in vals]

        ax.bar(x, heights, color=colors[idx],
               alpha=0.85, edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(BIN_ORDER, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(model, fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=13)

    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


def plot_length_top_prob(
    data: dict[str, dict[str, dict[str, float]]],
    title: str = "",
) -> Figure:
    """One subplot per model showing top_prob per length bin."""
    return _plot_length_metric(data, "mean_top_prob", "Top Prob", title=title)


def plot_length_ordinal_variance(
    data: dict[str, dict[str, dict[str, float]]],
    title: str = "",
) -> Figure:
    """One subplot per model showing ordinal_variance per length bin."""
    return _plot_length_metric(data, "mean_ordinal_variance", "Ordinal Variance", title=title)


def plot_length_confidence(
    data: dict[str, dict[str, dict[str, float]]],
    title: str = "",
) -> tuple[Figure, Figure]:
    """Return two figures: top_prob and ordinal_variance by length bin."""
    return (
        plot_length_top_prob(data, title=f"{title} — Top Prob" if title else "Top Prob by Length"),
        plot_length_ordinal_variance(data, title=f"{title} — Ordinal Variance" if title else "Ordinal Variance by Length"),
    )


def _plot_single_heatmap(
    ax,
    models: list[str],
    data: dict[str, dict[str, dict[str, float]]],
    metric: str,
) -> None:
    """Draw one heatmap panel on *ax* for a single metric (mae or rps)."""
    n_models = len(models)
    col_labels = [b for b in BIN_ORDER]
    n_cols = len(col_labels)

    matrix = np.full((n_models, n_cols), np.nan)
    for row_idx, model in enumerate(models):
        for col_idx, b in enumerate(BIN_ORDER):
            val = data[model].get(b, {}).get(metric)
            if val is not None:
                matrix[row_idx, col_idx] = val

    # Normalize per column for coloring (lower = better)
    col_mins = np.nanmin(matrix, axis=0)
    col_maxs = np.nanmax(matrix, axis=0)
    col_range = col_maxs - col_mins
    col_range[col_range == 0] = 1.0
    norm_matrix = (matrix - col_mins) / col_range

    ax.imshow(norm_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    for r in range(n_models):
        for c in range(n_cols):
            val = matrix[r, c]
            text = f"{val:.2f}" if not np.isnan(val) else ""
            ax.text(c, r, text, ha="center", va="center", fontsize=11,
                    color="black" if norm_matrix[r, c] < 0.73 else "white")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=12)
    ax.set_yticks(np.arange(n_models))
    ax.set_yticklabels(models, fontsize=13)
    ax.set_title(metric.upper(), fontsize=16, fontweight="bold")
    ax.tick_params(labelsize=12)


def plot_length_heatmap(
    data: dict[str, dict[str, dict[str, float]]],
    title: str = "",
) -> Figure:
    """Two-panel heatmap: left = MAE, right = RPS. Rows = models, columns = bins.

    Cells are annotated with 2-decimal numeric values. Color normalized per column.

    Args:
        data: {model: {bin_label: {mae, rps, ...}}}
        title: Figure suptitle.

    Returns:
        matplotlib Figure with 2 axes.
    """
    apply_neurips_style()
    models = list(data.keys())
    n_models = len(models)

    if n_models == 0:
        fig, _ = plt.subplots(1, 2, figsize=(10, 3), constrained_layout=True)
        if title:
            fig.suptitle(title, fontsize=18, fontweight="bold")
        return fig

    fig, (ax_mae, ax_rps) = plt.subplots(
        1, 2,
        figsize=(10, max(3, 1.0 * n_models)),
        constrained_layout=True,
    )

    _plot_single_heatmap(ax_mae, models, data, "mae")
    _plot_single_heatmap(ax_rps, models, data, "rps")

    # Only show y-labels on the left panel
    ax_rps.set_yticklabels([])

    if title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


# ---------------------------------------------------------------------------
# _from_run variants
# ---------------------------------------------------------------------------

def plot_length_mae_from_run(
    run_dir: Path,
    reference_path: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str = "",
) -> Figure:
    """Load length data from a run directory and plot MAE by bin."""
    from src.analysis.length_binning import load_length_data
    data = load_length_data(run_dir / "predictions.jsonl", reference_path, objective, learning_mode=learning_mode)
    return plot_length_mae(data, title=title)


def plot_length_agreement_from_run(
    run_dir: Path,
    reference_path: Path,
    expert_paths: list[Path],
    objective: str = "rps",
    title: str = "",
    label_min: int = 1,
    label_max: int = 10,
    metric: str = "kappa",
    learning_mode: str | None = None,
) -> Figure:
    """Load length agreement data from a run directory and plot per-bin agreement."""
    from src.analysis.length_binning import load_length_agreement_data
    data = load_length_agreement_data(
        run_dir / "predictions.jsonl", reference_path, expert_paths, objective,
        label_min=label_min, label_max=label_max, learning_mode=learning_mode,
    )
    return plot_length_agreement(data, metric=metric, title=title)


def plot_length_confidence_from_run(
    run_dir: Path,
    reference_path: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str = "",
) -> tuple[Figure, Figure]:
    """Load length data and return two figures: top_prob and ordinal_variance."""
    from src.analysis.length_binning import load_length_data
    data = load_length_data(run_dir / "predictions.jsonl", reference_path, objective, learning_mode=learning_mode)
    return plot_length_confidence(data, title=title)


def plot_length_heatmap_from_run(
    run_dir: Path,
    reference_path: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str = "",
) -> Figure:
    """Load length data from a run directory and plot heatmap."""
    from src.analysis.length_binning import load_length_data
    data = load_length_data(run_dir / "predictions.jsonl", reference_path, objective, learning_mode=learning_mode)
    return plot_length_heatmap(data, title=title)

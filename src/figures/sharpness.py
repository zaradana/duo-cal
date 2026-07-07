# src/figures/sharpness.py
"""Sharpness / uncertainty comparison — violin plots of confidence metrics per model."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL

_METRICS = [
    ("top_prob", "Top Probability"),
    ("ordinal_variance", "Ordinal Variance"),
    ("interval_width_80", "80% Interval Width"),
]


def load_sharpness_data(
    predictions_path: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Load per-item confidence metrics from predictions.jsonl.

    Returns:
        {model: {top_prob: [...], ordinal_variance: [...], interval_width_80: [...]}}
    """
    data: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    with open(predictions_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("calibration_objective") != objective:
                continue
            if learning_mode is not None and rec.get("learning_mode") != learning_mode:
                continue
            model = rec["model"]
            if "top_prob" in rec:
                data[model]["top_prob"].append(rec["top_prob"])
            if "ordinal_variance" in rec:
                data[model]["ordinal_variance"].append(rec["ordinal_variance"])
            if "central_interval_80" in rec:
                lo, hi = rec["central_interval_80"]
                data[model]["interval_width_80"].append(hi - lo)

    return dict(data)


def plot_sharpness(
    data: dict[str, dict[str, list[float]]],
    title: str = "Sharpness / Uncertainty Comparison",
) -> Figure:
    """Violin plots: one panel per metric, models on x-axis.

    Args:
        data: Output of load_sharpness_data.
        title: Overall figure title.
    """
    apply_neurips_style()

    if not data:
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    models = sorted(data.keys())
    n_models = len(models)
    colors = get_color_palette(n_models)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(SINGLE_COL * 3, SINGLE_COL),
        constrained_layout=True,
    )

    for ax, (key, label) in zip(axes, _METRICS):
        values = [data[m].get(key, []) for m in models]
        non_empty = [v for v in values if len(v) > 0]
        if not non_empty:
            ax.set_title(label)
            continue

        # Add jitter to near-constant arrays to avoid singular KDE covariance
        safe_values = []
        for v in values:
            arr = np.array(v, dtype=float)
            if len(arr) > 1 and np.ptp(arr) < 1e-4:
                arr = arr + np.random.default_rng(0).normal(0, 1e-3, len(arr))
            safe_values.append(arr)

        parts = ax.violinplot(
            safe_values,
            positions=range(n_models),
            showmeans=True,
            showmedians=True,
            showextrema=False,
        )

        # Color each violin body
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(colors[i])
            body.set_alpha(0.7)

        parts["cmeans"].set_color("black")
        parts["cmedians"].set_color("white")
        parts["cmedians"].set_linewidth(2)

        ax.set_xticks(range(n_models))
        ax.set_xticklabels(models, rotation=30, ha="right", fontsize=13)
        ax.set_title(label, fontsize=16, fontweight="bold")
        ax.set_ylabel(label, fontsize=14)
        ax.tick_params(labelsize=13)

    fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


def plot_sharpness_from_run(
    run_dir: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str | None = None,
) -> Figure:
    """Plot sharpness comparison directly from a run directory."""
    predictions_path = run_dir / "predictions.jsonl"
    data = load_sharpness_data(predictions_path, objective=objective, learning_mode=learning_mode)
    return plot_sharpness(
        data,
        title=title or f"Sharpness / Uncertainty ({objective.upper()})",
    )

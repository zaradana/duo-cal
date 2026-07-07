# src/figures/score_distribution.py
"""Model vs Ground Truth score distribution overlay."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL


def load_score_distributions(
    predictions_path: Path,
    objective: str = "rps",
    label_min: int = 1,
    label_max: int = 10,
    learning_mode: str | None = None,
) -> dict[str, list[float]]:
    """Load score frequency distributions from predictions.jsonl.

    Returns:
        {model_name: [freq_for_label_1, ..., freq_for_label_K],
         "ground_truth": [freq_for_label_1, ..., freq_for_label_K]}
    """
    model_counts: dict[str, Counter] = defaultdict(Counter)
    gt_counts: Counter = Counter()

    with open(predictions_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("calibration_objective") != objective:
                continue
            if learning_mode is not None and rec.get("learning_mode") != learning_mode:
                continue
            model = rec["model"]
            pred = rec.get("pred_median")
            true = rec.get("expert_hard_target")
            if pred is not None:
                model_counts[model][pred] += 1
            if true is not None:
                gt_counts[true] += 1

    labels = list(range(label_min, label_max + 1))
    result: dict[str, list[float]] = {}

    # Ground truth — normalize once (shared across models)
    gt_total = sum(gt_counts.values())
    if gt_total > 0:
        # Deduplicate: gt is the same for all models, use counts from first model's items
        # Actually gt_counts accumulates across all models, so divide by number of models
        n_models = len(model_counts) if model_counts else 1
        result["ground_truth"] = [gt_counts[k] / (gt_total) for k in labels]

    for model, counts in model_counts.items():
        total = sum(counts.values())
        if total > 0:
            result[model] = [counts[k] / total for k in labels]

    return result


def plot_score_distribution(
    data: dict[str, list[float]],
    label_min: int = 1,
    label_max: int = 10,
    title: str = "Score Distribution: Model vs Ground Truth",
) -> Figure:
    """One subplot per model, each showing model line vs ground truth.

    Args:
        data: Output of load_score_distributions.
        label_min: Minimum label value.
        label_max: Maximum label value.
        title: Figure title.
    """
    apply_neurips_style()

    if not data:
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    labels = list(range(label_min, label_max + 1))
    models = [k for k in sorted(data.keys()) if k != "ground_truth"]
    n_models = len(models)

    if n_models == 0:
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    colors = get_color_palette(n_models)
    ncols = min(n_models, 3)
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(SINGLE_COL * ncols, SINGLE_COL * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    gt = data.get("ground_truth")

    for idx, model in enumerate(models):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        bar_width = 0.35
        x = np.arange(len(labels))

        # Ground truth bars (left)
        if gt is not None:
            ax.bar(
                x - bar_width / 2, gt, bar_width,
                color="black", alpha=0.6, label="Ground Truth", zorder=3,
            )

        # Model bars (right)
        ax.bar(
            x + bar_width / 2, data[model], bar_width,
            color=colors[idx], alpha=0.8, label=model, zorder=3,
        )

        ax.set_xlabel("Score", fontsize=14)
        ax.set_ylabel("Frequency", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.tick_params(labelsize=13)
        ax.set_title(model, fontsize=16, fontweight="bold")
        ax.legend(fontsize=11, loc="upper right")

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


def plot_score_distribution_from_run(
    run_dir: Path,
    objective: str = "rps",
    label_min: int = 1,
    label_max: int = 10,
    learning_mode: str | None = None,
    title: str | None = None,
) -> Figure:
    """Plot score distribution overlay from a run directory."""
    predictions_path = run_dir / "predictions.jsonl"
    data = load_score_distributions(
        predictions_path, objective=objective,
        label_min=label_min, label_max=label_max,
        learning_mode=learning_mode,
    )
    return plot_score_distribution(
        data,
        label_min=label_min,
        label_max=label_max,
        title=title or f"Score Distribution ({objective.upper()})",
    )

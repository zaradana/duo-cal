# src/figures/distribution_shift.py
"""Per-item distribution shift: uncalibrated vs calibrated vs annotators."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, SINGLE_COL


def load_item_distributions(
    predictions_path: Path,
    objective: str = "dirichlet/ce_l2/soft",
    model: str | None = None,
    learning_mode: str | None = None,
) -> dict[str, dict]:
    """Load per-item uncalibrated and calibrated distributions.

    Returns:
        {item_id: {model, uncal, calibrated, gt, true_label, uncal_pred, cal_pred}}
    """
    uncal: dict[str, dict] = {}
    cal: dict[str, dict] = {}

    with open(predictions_path) as f:
        for line in f:
            rec = json.loads(line)
            if model is not None and rec["model"] != model:
                continue
            if learning_mode is not None and rec.get("learning_mode") != learning_mode:
                continue
            iid = rec["item_id"]
            obj = rec.get("calibration_objective")
            if obj == "uncalibrated":
                uncal[iid] = rec
            elif obj == objective:
                cal[iid] = rec

    result = {}
    for iid in uncal:
        if iid not in cal:
            continue
        # Build hard target (one-hot from expert median)
        K = len(uncal[iid]["pred_distribution"])
        hard_label = uncal[iid]["expert_hard_target"]
        label_min = 1  # inferred default
        hard_target = np.zeros(K)
        hard_idx = hard_label - label_min
        if 0 <= hard_idx < K:
            hard_target[hard_idx] = 1.0
        result[iid] = {
            "model": uncal[iid]["model"],
            "uncal": np.array(uncal[iid]["pred_distribution"]),
            "calibrated": np.array(cal[iid]["pred_distribution"]),
            "gt": hard_target,
            "gt_soft": np.array(uncal[iid]["expert_soft_target"]),
            "true_label": hard_label,
            "uncal_pred": uncal[iid]["pred_median"],
            "cal_pred": cal[iid]["pred_median"],
        }
    return result


def select_example_items(
    items: dict[str, dict],
    n: int = 2,
) -> list[tuple[str, str]]:
    """Select diverse example items automatically.

    Returns list of (item_id, subtitle) tuples:
      - One where uncalibrated is wrong and calibrated corrects it
      - One where uncalibrated is correct and calibrated preserves it
      - One where annotators disagree and calibrated captures it
    """
    selected = []

    # Case 1: Wrong → Correct
    for iid, item in items.items():
        if (np.max(item["uncal"]) > 0.8
            and item["uncal_pred"] != item["true_label"]
            and item["cal_pred"] == item["true_label"]):
            selected.append((iid, "(a) Wrong prediction corrected"))
            break

    # Case 2: Correct prediction preserved — both correct, calibrated still peaked
    for iid, item in items.items():
        if iid in [s[0] for s in selected]:
            continue
        if (item["uncal_pred"] == item["true_label"]
            and item["cal_pred"] == item["true_label"]
            and np.max(item["uncal"]) > 0.8
            and np.max(item["calibrated"]) > 0.4):
            selected.append((iid, "(b) Correct, confidence preserved"))
            break

    # Fill remaining slots if needed
    if len(selected) < n:
        for iid, item in items.items():
            if iid in [s[0] for s in selected]:
                continue
            if np.max(item["uncal"]) > 0.8:
                selected.append((iid, f"({chr(ord('a') + len(selected))}) Example"))
                if len(selected) >= n:
                    break

    return selected[:n]


def plot_distribution_shift(
    items: dict[str, dict],
    selected: list[tuple[str, str]],
    label_min: int = 1,
    label_k: int = 4,
    show_title: bool = True,
    title: str = "Distribution Shift",
) -> Figure:
    """Plot per-item distribution shift figure.

    Args:
        items: Output of load_item_distributions.
        selected: List of (item_id, subtitle) tuples.
        label_min: Minimum label value.
        label_k: Number of label categories.
        show_title: Whether to show the figure title.
        title: Figure title.
    """
    apply_neurips_style()

    n = len(selected)
    labels = list(range(label_min, label_min + label_k))
    x = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(
        1, n,
        figsize=(SINGLE_COL * n, SINGLE_COL * 0.9),
        constrained_layout=True,
    )
    if n == 1:
        axes = [axes]

    for ax, (iid, subtitle) in zip(axes, selected):
        item = items[iid]
        u = item["uncal"]
        d = item["calibrated"]
        gt = item["gt"]

        ax.bar(x - width, u, width, color="gray", alpha=0.7, label="Uncalibrated", zorder=3)
        ax.bar(x, d, width, color="#1F78B4", alpha=0.8, label="DUO-Cal", zorder=3)
        ax.bar(x + width, gt, width, color="#E31A1C", alpha=0.6, label="Expert median", zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Score", fontsize=20)
        ax.set_ylim(0, 1.05)
        ax.set_title(subtitle, fontsize=19)
        ax.tick_params(labelsize=18)

        if ax == axes[0]:
            ax.set_ylabel("Probability", fontsize=20)
            ax.legend(fontsize=16, loc="upper left")

    if show_title:
        fig.suptitle(title, fontsize=22, fontweight="bold")

    return fig


def plot_distribution_shift_from_run(
    run_dir: Path,
    objective: str = "dirichlet/ce_l2/soft",
    model: str | None = None,
    learning_mode: str | None = None,
    title: str | None = None,
    show_title: bool = True,
    n_examples: int = 2,
) -> Figure:
    """Plot distribution shift figure from a run directory.

    If model is None, uses the first model found in predictions.
    """
    predictions_path = run_dir / "predictions.jsonl"

    # Auto-detect model if not specified: pick the first one
    if model is None:
        with open(predictions_path) as f:
            first = json.loads(f.readline())
            model = first["model"]

    # Auto-detect label_min and label_k from the first prediction
    with open(predictions_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec["model"] == model and rec.get("calibration_objective") == "uncalibrated":
                label_k = len(rec["pred_distribution"])
                # Infer label_min from expert_hard_target range
                label_min = 1  # default
                break

    items = load_item_distributions(
        predictions_path, objective=objective,
        model=model, learning_mode=learning_mode,
    )

    if not items:
        import matplotlib
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    selected = select_example_items(items, n=n_examples)

    return plot_distribution_shift(
        items, selected,
        label_min=label_min, label_k=label_k,
        show_title=show_title,
        title=title or f"Distribution Shift ({model})",
    )

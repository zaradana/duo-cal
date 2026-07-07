# src/figures/agreement.py
"""Agreement bar chart — kappa, alpha, spearman per model vs expert consensus."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL


_METRIC_LABELS = {
    "kappa": "Cohen's κ",
    "alpha": "Krippendorff's α",
    "spearman_rho": "Spearman ρ",
}


def plot_agreement(
    agreement_data: dict[str, dict[str, float]],
    metrics: list[str] = ("kappa", "alpha", "spearman_rho"),
    baseline: dict[str, float] | None = None,
    title: str = "Model–Expert Agreement",
    uncalibrated: dict[str, dict[str, float]] | None = None,
) -> Figure:
    """Bar chart comparing each model's agreement with expert consensus.

    Args:
        agreement_data: {model: {kappa, alpha, spearman_rho, ...}}
        metrics: which agreement metrics to plot.
        baseline: expert-expert agreement values to show as horizontal lines.
        title: figure title.
        uncalibrated: uncalibrated agreement data {model: {kappa, ...}} to
            overlay as diamond markers on each bar for comparison.
    """
    apply_neurips_style()
    models = list(agreement_data.keys())
    n_models = len(models)
    n_metrics = len(metrics)

    if n_models == 0:
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    colors = get_color_palette(n_metrics)
    fig, ax = plt.subplots(
        figsize=(max(SINGLE_COL, n_models * 1.5 + 1), SINGLE_COL * 0.8),
        constrained_layout=True,
    )

    x = np.arange(n_models)
    bar_width = 0.8 / n_metrics

    for i, metric in enumerate(metrics):
        values = [agreement_data[m].get(metric, 0.0) for m in models]
        offset = (i - n_metrics / 2 + 0.5) * bar_width
        metric_label = _METRIC_LABELS.get(metric, metric)
        label = f"Model–Expert {metric_label}"
        bars = ax.bar(
            x + offset, values, bar_width * 0.9,
            color=colors[i], alpha=0.8, edgecolor="white", linewidth=0.5,
            label=label,
        )

        # Overlay uncalibrated values as diamond markers
        if uncalibrated:
            uncal_values = [
                uncalibrated[m].get(metric) if m in uncalibrated else None
                for m in models
            ]
            uncal_label = f"Uncalibrated {metric_label}" if i == 0 or not any(
                m in uncalibrated for m in models
            ) else None
            for j, val in enumerate(uncal_values):
                if val is not None:
                    ax.plot(
                        x[j] + offset, val,
                        marker="D", markersize=5, color=colors[i],
                        markeredgecolor="black", markeredgewidth=0.8,
                        zorder=5,
                        label=f"Uncalibrated {metric_label}" if j == 0 else None,
                    )

    # Expert-expert baseline — one dashed line per metric, matching bar color
    if baseline:
        for i, metric in enumerate(metrics):
            val = baseline.get(metric)
            if val is not None:
                metric_label = _METRIC_LABELS.get(metric, metric)
                ax.axhline(
                    val, color=colors[i], linestyle="--", linewidth=1.5,
                    alpha=0.7, label=f"Expert–Expert {metric_label}",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=13, rotation=30, ha="right")
    ax.set_ylabel("Agreement Score", fontsize=14)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.tick_params(axis="y", labelsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11, loc="upper right")

    return fig


def _load_baseline(agreement: dict, key: str) -> dict[str, float] | None:
    """Extract a baseline dict (expert_expert or crowd_expert) from agreement."""
    baseline_row = agreement.get("baseline", {})
    ee = baseline_row.get(key, {})
    if not ee:
        return None
    baseline = {}
    for k in ("kappa", "alpha", "spearman_rho"):
        val = ee.get(k)
        if val is not None:
            baseline[k] = val
    return baseline or None


def _load_uncalibrated(
    agreement: dict, learning_mode: str | None, section: str,
) -> dict[str, dict[str, float]] | None:
    """Load uncalibrated agreement data for the given learning mode.

    Args:
        agreement: full agreement.json dict.
        learning_mode: "zero", "few", or None.
        section: "expert_model" or "crowd_model".

    Returns:
        {model: {kappa, alpha, spearman_rho, ...}} or None.
    """
    from src.figures.styles import metrics_lookup as _ml
    uncal_row = _ml(agreement, "uncalibrated", learning_mode)
    if not uncal_row:
        return None
    data = uncal_row.get(section, {})
    return data or None


def plot_agreement_from_run(
    run_dir: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str | None = None,
) -> Figure:
    """Plot expert-model agreement bar chart from a run directory."""
    agreement_path = run_dir / "agreement.json"
    if not agreement_path.exists():
        fig, _ = plt.subplots()
        return fig

    from src.figures.styles import metrics_lookup as _ml
    agreement = json.loads(agreement_path.read_text())
    row = _ml(agreement, objective, learning_mode) or {}
    expert_model = row.get("expert_model", {})
    baseline = _load_baseline(agreement, "expert_expert")

    # Load uncalibrated data for comparison (skip if already plotting uncalibrated)
    uncalibrated = None
    if objective != "uncalibrated":
        uncalibrated = _load_uncalibrated(agreement, learning_mode, "expert_model")

    return plot_agreement(
        expert_model,
        baseline=baseline,
        title=title or f"Model–Expert Agreement ({objective})",
        uncalibrated=uncalibrated,
    )


def plot_crowd_agreement_from_run(
    run_dir: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str | None = None,
) -> Figure | None:
    """Plot crowd-model agreement bar chart from a run directory.

    Returns None if no crowd data is available.
    """
    agreement_path = run_dir / "agreement.json"
    if not agreement_path.exists():
        return None

    from src.figures.styles import metrics_lookup as _ml
    agreement = json.loads(agreement_path.read_text())
    row = _ml(agreement, objective, learning_mode) or {}
    crowd_model = row.get("crowd_model", {})

    if not crowd_model:
        return None

    baseline = _load_baseline(agreement, "crowd_expert")

    # Load uncalibrated data for comparison (skip if already plotting uncalibrated)
    uncalibrated = None
    if objective != "uncalibrated":
        uncalibrated = _load_uncalibrated(agreement, learning_mode, "crowd_model")

    return plot_agreement(
        crowd_model,
        baseline=baseline,
        title=title or f"Model–Crowd Agreement ({objective})",
        uncalibrated=uncalibrated,
    )

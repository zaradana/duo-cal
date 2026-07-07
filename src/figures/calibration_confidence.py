# src/figures/calibration_confidence.py
"""Calibration vs Confidence scatter plots — one point per model."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL

# (metrics.json key, axis label)
_CAL_METRICS = [
    ("ece", "ECE ↓"),
    ("ace", "ACE ↓"),
    ("sce", "SCE ↓"),
]

# (data dict key, axis label)
_CONF_METRICS = [
    ("mean_top_prob", "Top Probability ↑"),
    ("mean_within_1_prob", "Within-1 Probability ↑"),
    ("mean_interval_width_80", "80% Interval Width ↓"),
]


def load_calibration_confidence_data(
    run_dir: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
) -> dict[str, dict[str, float]]:
    """Load per-model calibration errors and mean confidence metrics.

    Returns:
        {model: {ece, ace, sce, mean_top_prob, mean_within_1_prob, mean_interval_width_80}}
    """
    # Calibration errors from metrics.json
    metrics_path = run_dir / "metrics.json"
    model_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    # Confidence metrics from predictions.jsonl (mean per model)
    # Predictions don't include decoder in their objective key, so strip it
    # metrics key: "temperature/ce_l2/soft/median" → predictions key: "temperature/ce_l2/soft"
    _decoders = {"median", "expected", "mode"}
    pred_objective = objective
    obj_parts = objective.split("/")
    if obj_parts[-1] in _decoders:
        pred_objective = "/".join(obj_parts[:-1])

    predictions_path = run_dir / "predictions.jsonl"
    accum: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    if predictions_path.exists():
        with open(predictions_path) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("calibration_objective") != pred_objective:
                    continue
                if learning_mode is not None and rec.get("learning_mode") != learning_mode:
                    continue
                model = rec["model"]
                if "top_prob" in rec:
                    accum[model]["top_prob"].append(rec["top_prob"])
                if "within_1_prob" in rec:
                    accum[model]["within_1_prob"].append(rec["within_1_prob"])
                if "central_interval_80" in rec:
                    lo, hi = rec["central_interval_80"]
                    accum[model]["interval_width_80"].append(hi - lo)

    # Merge calibration + confidence
    result: dict[str, dict[str, float]] = {}
    all_models = set(model_metrics.keys()) | set(accum.keys())

    for model in all_models:
        entry: dict[str, float] = {}

        # Calibration scores — lookup handles both slash and underscore formats
        from src.figures.styles import metrics_lookup as _ml
        row = _ml(model_metrics.get(model, {}), objective, learning_mode) or {}
        for key in ("ece", "ace", "sce"):
            val = row.get(key)
            if val is not None:
                entry[key] = val

        # Mean confidence
        for raw_key, out_key in [
            ("top_prob", "mean_top_prob"),
            ("within_1_prob", "mean_within_1_prob"),
            ("interval_width_80", "mean_interval_width_80"),
        ]:
            vals = accum.get(model, {}).get(raw_key, [])
            if vals:
                entry[out_key] = float(np.mean(vals))

        if entry:
            result[model] = entry

    return result


def _data_range(
    values: list[float], pad_frac: float = 0.1, upper_cap: float | None = None,
) -> tuple[float, float]:
    """Compute axis limits from data with padding."""
    if not values:
        return 0.0, 1.0
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else abs(hi) * 0.2 or 0.1
    pad = span * pad_frac
    top = hi + pad
    if upper_cap is not None:
        top = min(top, upper_cap)
    return max(0.0, lo - pad), top


_MARKERS = ["o", "s", "D", "^", "P", "h", "v", "X"]

_BOLD_COLORS = [
    "#D95F02",  # bold orange
    "#1B9E77",  # teal
    "#7570B3",  # purple
    "#E7298A",  # magenta
    "#1F78B4",  # strong blue
    "#E31A1C",  # red
    "#33A02C",  # green
    "#222222",  # near-black
]


def plot_calibration_confidence(
    data: dict[str, dict[str, float]],
    title: str = "Calibration vs Confidence",
    uncalibrated_data: dict[str, dict[str, float]] | None = None,
    show_title: bool = True,
) -> Figure:
    """3×3 scatter grid: rows = confidence metrics, cols = calibration metrics.

    Each point is one model with a unique marker and bold color.
    Arrows connect uncalibrated (open) to calibrated (filled).
    """
    apply_neurips_style()

    if not data and not uncalibrated_data:
        fig, _ = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
        return fig

    # Merge model lists from both datasets for consistent styling
    all_model_set = set(data.keys())
    if uncalibrated_data:
        all_model_set |= set(uncalibrated_data.keys())
    models = sorted(all_model_set)
    n_models = len(models)
    model_colors = {m: _BOLD_COLORS[i % len(_BOLD_COLORS)] for i, m in enumerate(models)}
    model_markers = {m: _MARKERS[i % len(_MARKERS)] for i, m in enumerate(models)}

    fig, axes = plt.subplots(
        len(_CONF_METRICS), len(_CAL_METRICS),
        figsize=(SINGLE_COL * len(_CAL_METRICS), SINGLE_COL * len(_CONF_METRICS)),
        constrained_layout=True,
        squeeze=False,
    )

    for row, (conf_key, conf_label) in enumerate(_CONF_METRICS):
        for col, (cal_key, cal_label) in enumerate(_CAL_METRICS):
            ax = axes[row][col]

            # Collect all x/y values for axis range computation
            all_xs: list[float] = []
            all_ys: list[float] = []

            # --- Uncalibrated points (open markers) ---
            uncal_points: dict[str, tuple[float, float]] = {}
            if uncalibrated_data:
                for model in models:
                    entry = uncalibrated_data.get(model, {})
                    x = entry.get(cal_key)
                    y = entry.get(conf_key)
                    if x is not None and y is not None:
                        ax.scatter(
                            x, y,
                            marker=model_markers[model],
                            facecolors="none",
                            edgecolors=model_colors[model],
                            s=160, zorder=4, linewidths=2.0,
                        )
                        all_xs.append(x)
                        all_ys.append(y)
                        uncal_points[model] = (x, y)

            # --- Calibrated points (filled markers, one batch scatter) ---
            cal_points: dict[str, tuple[float, float]] = {}
            batch_xs: list[float] = []
            batch_ys: list[float] = []
            batch_colors: list[str] = []
            batch_markers_list: list[str] = []
            for model in models:
                entry = data.get(model, {})
                x = entry.get(cal_key)
                y = entry.get(conf_key)
                if x is not None and y is not None:
                    batch_xs.append(x)
                    batch_ys.append(y)
                    batch_colors.append(model_colors[model])
                    batch_markers_list.append(model_markers[model])
                    all_xs.append(x)
                    all_ys.append(y)
                    cal_points[model] = (x, y)

            # Scatter all calibrated points in one call (uniform marker per batch)
            if batch_xs:
                # Use first marker for the batch scatter (for PathCollection unity)
                ax.scatter(
                    batch_xs, batch_ys,
                    c=batch_colors,
                    s=160, zorder=5,
                    edgecolors="white", linewidths=0.8,
                )

            # Annotate model labels on first panel only (col==0, row==0)
            if row == 0 and col == 0:
                for model, (x, y) in cal_points.items():
                    ax.annotate(
                        model,
                        xy=(x, y),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=9,
                        color=model_colors[model],
                    )

            # --- Arrows from uncalibrated to calibrated ---
            for model in uncal_points:
                if model in cal_points:
                    ux, uy = uncal_points[model]
                    cx, cy = cal_points[model]
                    ax.annotate(
                        "", xy=(cx, cy), xytext=(ux, uy),
                        arrowprops=dict(
                            arrowstyle="-|>",
                            color=model_colors[model],
                            lw=1.4, alpha=0.7,
                            shrinkA=5, shrinkB=5,
                        ),
                        zorder=3,
                    )

            # --- Axis limits: fit to data with extra room for labels ---
            ax.set_xlim(*_data_range(all_xs, pad_frac=0.25, upper_cap=1.0))
            y_cap = None if conf_key == "mean_interval_width_80" else 1.0
            ax.set_ylim(*_data_range(all_ys, pad_frac=0.25, upper_cap=y_cap))

            ax.set_xlabel(cal_label, fontsize=18)
            ax.set_ylabel(conf_label, fontsize=18)
            ax.tick_params(labelsize=16)

            if row == 0:
                ax.set_title(cal_label, fontsize=20, fontweight="bold")

    # Legend: one entry per model (color + marker) + style indicators
    from matplotlib.lines import Line2D
    legend_elements = []
    for model in models:
        legend_elements.append(
            Line2D([0], [0], marker=model_markers[model], color='w',
                   markerfacecolor=model_colors[model],
                   markeredgecolor=model_colors[model],
                   markersize=9, label=model)
        )
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=8, label='Calibrated (filled)')
    )
    if uncalibrated_data:
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
                   markeredgecolor='gray', markersize=8, markeredgewidth=1.8,
                   label='Uncalibrated (open)')
        )
    fig.legend(handles=legend_elements, loc='lower center',
               ncol=min(len(legend_elements), 4),
               fontsize=16, frameon=False,
               bbox_to_anchor=(0.5, -0.08))

    if show_title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    return fig


def plot_calibration_confidence_from_run(
    run_dir: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
    title: str | None = None,
    show_title: bool = True,
) -> Figure:
    """Plot calibration vs confidence scatter from a run directory."""
    data = load_calibration_confidence_data(run_dir, objective=objective, learning_mode=learning_mode)

    # Load uncalibrated data for the same learning mode as hollow-circle overlay
    # Extract decoder from objective (e.g. "temperature/ce_l2/soft/median" → "median")
    # so uncalibrated key matches format "uncalibrated/median"
    uncalibrated_data = None
    if objective != "uncalibrated" and not objective.startswith("uncalibrated"):
        _decoders = {"median", "expected", "mode"}
        obj_parts = objective.split("/")
        decoder = obj_parts[-1] if obj_parts[-1] in _decoders else None
        uncal_obj = f"uncalibrated/{decoder}" if decoder else "uncalibrated"
        uncalibrated_data = load_calibration_confidence_data(
            run_dir, objective=uncal_obj, learning_mode=learning_mode,
        )
        # Drop models with no usable data
        uncalibrated_data = {
            m: v for m, v in uncalibrated_data.items() if v
        } or None

    return plot_calibration_confidence(
        data,
        title=title or f"Calibration vs Confidence ({objective.upper()})",
        uncalibrated_data=uncalibrated_data,
        show_title=show_title,
    )

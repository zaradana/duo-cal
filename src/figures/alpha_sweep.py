"""Alpha sweep figures: metrics vs alpha for the rps_ce blended objective."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL


def _plot_alpha_metric(
    sweep_data: dict[str, dict[float, tuple[float, float]]],
    ylabel: str,
    title: str,
) -> Figure:
    """Shared plotting logic: metric vs alpha with CI bands.

    sweep_data: {label: {alpha: (mean, ci_half_width)}}
    """
    apply_neurips_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))

    colors = get_color_palette(len(sweep_data))
    for i, (label, by_alpha) in enumerate(sweep_data.items()):
        alphas = sorted(by_alpha.keys())
        means = [by_alpha[a][0] for a in alphas]
        cis = [by_alpha[a][1] for a in alphas]
        ax.plot(alphas, means, marker="o", color=colors[i], label=label, markersize=4)
        ax.fill_between(
            alphas,
            [m - c for m, c in zip(means, cis)],
            [m + c for m, c in zip(means, cis)],
            alpha=0.15, color=colors[i],
        )

    ax.set_xlabel("α (CE blend weight)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.set_xlim(-0.02, 1.02)

    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.text(0.0, ax.get_ylim()[1], "pure RPS", ha="left", va="bottom", fontsize=6, color="gray")
    ax.text(1.0, ax.get_ylim()[1], "pure CE", ha="right", va="bottom", fontsize=6, color="gray")

    return fig


def plot_alpha_sweep(
    sweep_data: dict[str, dict[float, tuple[float, float]]],
    metric: str = "rps",
) -> Figure:
    """RPS vs alpha with CI bands."""
    return _plot_alpha_metric(sweep_data, metric.upper(), f"Effect of α on {metric.upper()}")


def plot_alpha_sweep_kappa(
    sweep_data: dict[str, dict[float, tuple[float, float]]],
) -> Figure:
    """Weighted Cohen's kappa vs alpha with CI bands."""
    return _plot_alpha_metric(sweep_data, "Weighted κ", "Effect of α on agreement")


def plot_alpha_sweep_top_prob(
    sweep_data: dict[str, dict[float, tuple[float, float]]],
) -> Figure:
    """Mean top probability vs alpha with CI bands."""
    return _plot_alpha_metric(sweep_data, "Mean top prob", "Effect of α on confidence")


def plot_alpha_sweep_diversity(
    sweep_data: dict[str, dict[float, tuple[float, float]]],
) -> Figure:
    """Unique predicted modes vs alpha with CI bands."""
    return _plot_alpha_metric(sweep_data, "Unique predicted modes", "Prediction diversity vs α")

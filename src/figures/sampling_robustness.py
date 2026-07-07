"""Sampling robustness figures: convergence curves and minimum viable N."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL, DOUBLE_COL


def plot_convergence_curves(
    convergence_data: dict[str, dict[int, tuple[float, float]]],
    n_values: list[int],
    metric: str,
    logprobs_baseline: float,
) -> Figure:
    """Calibration quality vs N, one curve per method. Mean ± 95% CI.

    convergence_data: {method_name: {N: (mean, ci_half_width)}}
    """
    apply_neurips_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))

    if convergence_data:
        colors = get_color_palette(len(convergence_data))
        for i, (method, by_n) in enumerate(convergence_data.items()):
            ns = sorted(by_n.keys())
            means = [by_n[n][0] for n in ns]
            cis = [by_n[n][1] for n in ns]
            ax.plot(ns, means, marker="o", color=colors[i], label=method, markersize=4)
            ax.fill_between(
                ns,
                [m - c for m, c in zip(means, cis)],
                [m + c for m, c in zip(means, cis)],
                alpha=0.15, color=colors[i],
            )

    ax.axhline(logprobs_baseline, color="black", linestyle="--", linewidth=0.8, label="logprobs")
    ax.set_xlabel("N (samples)")
    ax.set_ylabel(metric.upper())
    ax.set_xscale("log")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Convergence curves")
    return fig


def plot_minimum_viable_n(min_n_data: dict[str, int | None]) -> Figure:
    """Bar chart of N* per method.

    min_n_data: {method: N* or None}
    """
    apply_neurips_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))

    methods = [m for m, v in min_n_data.items() if v is not None]
    values = [min_n_data[m] for m in methods]

    if methods:
        colors = get_color_palette(len(methods))
        ax.bar(range(len(methods)), values, color=colors)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m.split("/")[0] for m in methods], rotation=30, ha="right", fontsize=7)

    ax.set_ylabel("Minimum viable N")
    ax.set_title("N* per method")
    return fig


def build_sampling_robustness_figure(
    convergence_data: dict,
    n_values: list[int],
    metric: str,
    logprobs_baseline: float,
    min_n_data: dict,
) -> Figure:
    """Compose 1×2 figure for the paper."""
    apply_neurips_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.5))

    # Panel (a): convergence curves
    ax = axes[0]
    if convergence_data:
        colors = get_color_palette(len(convergence_data))
        for i, (method, by_n) in enumerate(convergence_data.items()):
            ns = sorted(by_n.keys())
            means = [by_n[n_][0] for n_ in ns]
            cis = [by_n[n_][1] for n_ in ns]
            ax.plot(ns, means, marker="o", color=colors[i], label=method, markersize=3)
            ax.fill_between(ns, [m - c for m, c in zip(means, cis)],
                            [m + c for m, c in zip(means, cis)], alpha=0.15, color=colors[i])
    ax.axhline(logprobs_baseline, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("N")
    ax.set_ylabel(metric.upper())
    ax.set_xscale("log")
    ax.set_title("(a) Convergence")
    ax.legend(fontsize=5, loc="upper right")

    # Panel (b): minimum viable N
    ax = axes[1]
    valid = {m: v for m, v in min_n_data.items() if v is not None}
    if valid:
        ms = list(valid.keys())
        ax.bar(range(len(ms)), [valid[m] for m in ms], color=get_color_palette(len(ms)))
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([m.split("/")[0] for m in ms], rotation=30, ha="right", fontsize=6)
    ax.set_title("(b) Min viable N")

    return fig

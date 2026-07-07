# src/figures/trajectory.py
"""Figure 5: Emotion trajectory — expected intensity with uncertainty bands."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL


def plot_trajectory_expected(
    trajectory_data: dict,
    title: str = "Emotion Trajectory",
    ylabel: str = "Expected Intensity",
    label_min: int = 0,
) -> Figure:
    """Plot expected score with uncertainty bands (mu +/- sigma).

    Uses raw probability distributions to compute:
    - mu_t = sum(k * p_t(k)) for each turn
    - sigma_t = sqrt(sum((k - mu_t)^2 * p_t(k)))
    """
    apply_neurips_style()

    turns = trajectory_data["turn_ids"]
    true_scores = trajectory_data.get("true_scores")
    distributions = trajectory_data.get("distributions", {})
    colors = get_color_palette(max(len(distributions), 1))

    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))

    if true_scores:
        ax.plot(
            turns, true_scores, "k-", linewidth=2, marker="s",
            markersize=5, label="Expert", zorder=10,
        )

    for (model_name, dists), color in zip(distributions.items(), colors):
        valid_turns = []
        mus = []
        sigmas = []
        for t, dist in zip(turns, dists):
            if dist is None:
                continue
            d = np.array(dist)
            labels = np.arange(label_min, label_min + len(d))
            mu = float(np.sum(labels * d))
            var = float(np.sum((labels - mu) ** 2 * d))
            sigma = float(np.sqrt(var))
            valid_turns.append(t)
            mus.append(mu)
            sigmas.append(sigma)

        if not valid_turns:
            continue

        mus_arr = np.array(mus)
        sigmas_arr = np.array(sigmas)

        ax.fill_between(
            valid_turns, mus_arr - sigmas_arr, mus_arr + sigmas_arr,
            color=color, alpha=0.2,
        )
        ax.plot(
            valid_turns, mus_arr, "-o", color=color,
            label=model_name, markersize=4, linewidth=1.5,
        )

    ax.set_xlabel("Turn")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(turns)
    ax.legend()

    return fig

"""Sampling simulator: draw empirical distributions from true distributions."""
from __future__ import annotations

import numpy as np


def draw_empirical_distribution(
    true_dist: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n samples from true_dist, return empirical distribution (K,).

    Uses rng.choice on label indices, builds count vector, normalizes.
    Zero-count categories are 0.0 in the returned array.
    """
    K = len(true_dist)
    samples = rng.choice(K, size=n, p=true_dist)
    counts = np.bincount(samples, minlength=K)
    return counts / n


def simulate_convergence_single_item(
    true_dist: np.ndarray,
    n_values: list[int],
    n_trials: int,
    rng: np.random.Generator,
) -> dict[int, list[np.ndarray]]:
    """For each N, draw n_trials empirical distributions.

    Returns {N: [empirical_dist_0, ..., empirical_dist_{n_trials-1}]}.
    """
    result: dict[int, list[np.ndarray]] = {}
    for n in n_values:
        trials = []
        for _ in range(n_trials):
            emp = draw_empirical_distribution(true_dist, n, rng)
            trials.append(emp)
        result[n] = trials
    return result

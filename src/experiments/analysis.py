"""Analysis functions for sampling robustness experiments (D)."""
from __future__ import annotations

from src.experiments.convergence_runner import ConvergenceResult


def compute_minimum_viable_n(
    convergence_results: list[ConvergenceResult],
    logprobs_baseline: float,
    threshold: float = 0.95,
    metric: str = "rps",
    method: str = "uncalibrated",
) -> int | None:
    """Smallest N where mean metric(N) reaches threshold of logprobs baseline.

    'Reaches threshold' means: mean_metric(N) <= logprobs_baseline / threshold.
    (Lower metric = better, so we want metric close to baseline.)
    """
    # Group by N
    by_n: dict[int, list[float]] = {}
    for r in convergence_results:
        if r.method != method:
            continue
        val = getattr(r, metric)
        by_n.setdefault(r.n, []).append(val)

    target = logprobs_baseline / threshold  # metric must be at most this to qualify

    for n in sorted(by_n.keys()):
        mean_val = sum(by_n[n]) / len(by_n[n])
        if mean_val <= target:
            return n
    return None

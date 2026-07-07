import numpy as np
import pytest


def test_minimum_viable_n_finds_correct_threshold():
    from src.experiments.analysis import compute_minimum_viable_n
    from src.experiments.convergence_runner import ConvergenceResult
    # Create results where quality improves with N
    # At threshold=0.95, target = baseline / 0.95 ≈ 1.053 * baseline
    # So mean_metric(N) must be <= logprobs_baseline / 0.95
    results = []
    for n in [5, 10, 20, 50, 100]:
        for trial in range(5):
            results.append(ConvergenceResult(
                model="m", emotion="e", n=n, trial=trial,
                method="uncalibrated",
                rps=0.5 / n,  # N=100 → 0.005, N=50 → 0.01, N=20 → 0.025
                wasserstein_1=0.5 / n,
                mae=0.5, kappa=0.5,
            ))
    # logprobs baseline: 0.005. target = 0.005 / 0.95 ≈ 0.00526
    # N=100: mean=0.005 ≤ 0.00526 ✓ (first qualifying N)
    logprobs_baseline = 0.005
    min_n = compute_minimum_viable_n(results, logprobs_baseline, threshold=0.95, metric="rps")
    assert min_n is not None
    assert min_n == 100  # only N=100 achieves within 5% of logprobs


def test_minimum_viable_n_returns_none_when_unreachable():
    from src.experiments.analysis import compute_minimum_viable_n
    from src.experiments.convergence_runner import ConvergenceResult
    results = []
    for n in [5, 10]:
        for trial in range(5):
            results.append(ConvergenceResult(
                model="m", emotion="e", n=n, trial=trial,
                method="uncalibrated", rps=10.0, wasserstein_1=10.0,
                mae=1.0, kappa=0.0,
            ))
    # Very low baseline — unreachable
    min_n = compute_minimum_viable_n(results, 0.001, threshold=0.95, metric="rps")
    assert min_n is None


def test_minimum_viable_n_returns_smallest_n():
    from src.experiments.analysis import compute_minimum_viable_n
    from src.experiments.convergence_runner import ConvergenceResult
    results = []
    # All N values achieve the threshold
    for n in [5, 10, 20]:
        for trial in range(5):
            results.append(ConvergenceResult(
                model="m", emotion="e", n=n, trial=trial,
                method="uncalibrated", rps=0.01, wasserstein_1=0.01,
                mae=0.5, kappa=0.5,
            ))
    min_n = compute_minimum_viable_n(results, 0.01, threshold=0.95, metric="rps")
    assert min_n == 5  # smallest N that qualifies

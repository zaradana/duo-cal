import numpy as np
import pytest


def test_draw_empirical_uniform_converges():
    """Large N from uniform → close to uniform."""
    from src.experiments.sampling_simulator import draw_empirical_distribution
    rng = np.random.default_rng(42)
    true_dist = np.ones(10) / 10
    emp = draw_empirical_distribution(true_dist, n=10000, rng=rng)
    assert emp.shape == (10,)
    assert abs(emp.sum() - 1.0) < 1e-10
    # Total variation should be small
    tv = 0.5 * np.sum(np.abs(emp - true_dist))
    assert tv < 0.05


def test_draw_empirical_point_mass_is_exact():
    """P = delta_k → all samples at k."""
    from src.experiments.sampling_simulator import draw_empirical_distribution
    rng = np.random.default_rng(42)
    true_dist = np.zeros(10)
    true_dist[3] = 1.0
    emp = draw_empirical_distribution(true_dist, n=100, rng=rng)
    assert emp[3] == 1.0
    assert np.sum(emp) == 1.0


def test_draw_preserves_support():
    """Samples only land on non-zero categories."""
    from src.experiments.sampling_simulator import draw_empirical_distribution
    rng = np.random.default_rng(42)
    true_dist = np.array([0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emp = draw_empirical_distribution(true_dist, n=100, rng=rng)
    # No mass on zero-probability categories
    assert emp[0] == 0.0
    assert emp[4] == 0.0
    assert emp[9] == 0.0
    # All mass on categories 2 and 3
    assert emp[2] > 0.0
    assert emp[3] > 0.0


def test_different_seeds_give_different_results():
    from src.experiments.sampling_simulator import draw_empirical_distribution
    true_dist = np.ones(10) / 10
    emp1 = draw_empirical_distribution(true_dist, n=20, rng=np.random.default_rng(1))
    emp2 = draw_empirical_distribution(true_dist, n=20, rng=np.random.default_rng(2))
    assert not np.allclose(emp1, emp2)


def test_simulate_convergence_returns_correct_shapes():
    from src.experiments.sampling_simulator import simulate_convergence_single_item
    rng = np.random.default_rng(42)
    true_dist = np.ones(10) / 10
    n_values = [5, 10, 20]
    n_trials = 3
    result = simulate_convergence_single_item(true_dist, n_values, n_trials, rng)
    assert set(result.keys()) == {5, 10, 20}
    for n in n_values:
        assert len(result[n]) == n_trials
        for dist in result[n]:
            assert dist.shape == (10,)


def test_simulate_convergence_distributions_sum_to_one():
    from src.experiments.sampling_simulator import simulate_convergence_single_item
    rng = np.random.default_rng(42)
    true_dist = np.array([0.1, 0.2, 0.3, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    result = simulate_convergence_single_item(true_dist, [10, 50], 5, rng)
    for n, trials in result.items():
        for dist in trials:
            assert abs(dist.sum() - 1.0) < 1e-10


def test_large_n_converges_to_true_dist():
    """TV distance should decrease with N."""
    from src.experiments.sampling_simulator import simulate_convergence_single_item
    rng = np.random.default_rng(42)
    true_dist = np.array([0.1, 0.2, 0.3, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    result = simulate_convergence_single_item(true_dist, [5, 200], 30, rng)
    # Mean TV at N=5 should be larger than at N=200
    tv_5 = np.mean([0.5 * np.sum(np.abs(d - true_dist)) for d in result[5]])
    tv_200 = np.mean([0.5 * np.sum(np.abs(d - true_dist)) for d in result[200]])
    assert tv_5 > tv_200

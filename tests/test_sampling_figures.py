import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure


def test_plot_convergence_curves_returns_figure():
    from src.figures.sampling_robustness import plot_convergence_curves
    data = {
        "uncalibrated": {5: (0.15, 0.02), 10: (0.12, 0.01), 50: (0.08, 0.005)},
        "temperature/rps/soft": {5: (0.13, 0.02), 10: (0.10, 0.01), 50: (0.06, 0.004)},
    }
    fig = plot_convergence_curves(data, n_values=[5, 10, 50], metric="rps", logprobs_baseline=0.05)
    assert isinstance(fig, Figure)


def test_plot_convergence_curves_handles_empty_data():
    from src.figures.sampling_robustness import plot_convergence_curves
    fig = plot_convergence_curves({}, n_values=[5, 10], metric="rps", logprobs_baseline=0.05)
    assert isinstance(fig, Figure)


def test_plot_minimum_viable_n_returns_figure():
    from src.figures.sampling_robustness import plot_minimum_viable_n
    min_n_data = {
        "uncalibrated": 50,
        "temperature/rps/soft": 20,
        "histogram_binning/rps/soft": 10,
    }
    fig = plot_minimum_viable_n(min_n_data)
    assert isinstance(fig, Figure)


def test_build_sampling_robustness_figure_returns_figure():
    from src.figures.sampling_robustness import build_sampling_robustness_figure
    convergence_data = {
        "uncalibrated": {5: (0.15, 0.02), 10: (0.12, 0.01)},
    }
    min_n_data = {"uncalibrated": 50}
    fig = build_sampling_robustness_figure(
        convergence_data=convergence_data,
        n_values=[5, 10],
        metric="rps",
        logprobs_baseline=0.05,
        min_n_data=min_n_data,
    )
    assert isinstance(fig, Figure)

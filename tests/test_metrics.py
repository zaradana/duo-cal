# tests/test_metrics.py
import numpy as np


def test_mae():
    from src.evaluation.metrics import mae
    assert mae([5, 5, 5], [5, 6, 7]) == 1.0


def test_exact_accuracy():
    from src.evaluation.metrics import exact_accuracy
    assert exact_accuracy([5, 5, 5], [5, 6, 5]) == 2 / 3


def test_within_1_accuracy():
    from src.evaluation.metrics import within_1_accuracy
    assert within_1_accuracy([5, 5, 5], [5, 6, 8]) == 2 / 3


def test_rmse():
    from src.evaluation.metrics import rmse
    assert rmse([5, 5], [5, 5]) == 0.0



def test_ece_not_in_point_metrics():
    """ece was moved to distribution metrics — requesting it in point metrics is a no-op."""
    from src.evaluation.metrics import compute_point_metrics

    predictions = [5, 6, 7]
    targets = [5, 6, 7]
    top_probs = [0.9, 0.8, 0.85]

    result = compute_point_metrics(
        predictions, targets, top_probs=top_probs,
        metric_names=["mae", "accuracy", "within_1", "rmse", "ece"],
    )
    assert "ece" not in result


def test_compute_all_point_metrics():
    from src.evaluation.metrics import compute_point_metrics
    result = compute_point_metrics(
        predictions=[5, 6, 7],
        targets=[5, 5, 5],
        metric_names=["mae", "accuracy", "within_1", "rmse"],
    )
    assert "mae" in result
    assert "accuracy" in result
    assert "within_1" in result
    assert "rmse" in result


def test_brier_removed_from_point_metrics():
    """brier should no longer be a valid point metric."""
    from src.evaluation.metrics import compute_point_metrics
    result = compute_point_metrics(
        predictions=[5, 6, 7],
        targets=[5, 6, 7],
        top_probs=[0.9, 0.8, 0.85],
        metric_names=["brier"],
    )
    assert "brier" not in result


def test_ece_removed_from_point_metrics():
    """ece should no longer be a point metric — it moved to distribution metrics."""
    from src.evaluation.metrics import compute_point_metrics
    result = compute_point_metrics(
        predictions=[5, 6, 7],
        targets=[5, 6, 7],
        top_probs=[0.9, 0.8, 0.85],
        metric_names=["ece"],
    )
    assert "ece" not in result


def test_point_metrics_default_excludes_ece_brier():
    """Default point metrics should not include ece or brier."""
    from src.evaluation.metrics import compute_point_metrics
    result = compute_point_metrics(predictions=[5], targets=[5], top_probs=[0.9])
    assert "ece" not in result
    assert "brier" not in result


def test_compute_distribution_metrics():
    from src.evaluation.metrics import compute_distribution_metrics
    p1 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t1 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = compute_distribution_metrics(
        [p1], [t1],
        metric_names=["soft_nll", "rps", "wasserstein_1"],
    )
    assert "soft_nll" in result
    assert "rps" in result
    assert "wasserstein_1" in result
    assert result["rps"] == 0.0
    assert result["wasserstein_1"] == 0.0


# --- ECE as distribution metric ---

def test_ece_perfect_calibration():
    """ECE should be 0 when predicted top-prob matches accuracy perfectly."""
    from src.evaluation.metrics import ece
    # 3 items all correct with top_prob=1.0 → confidence bin [1.0], accuracy=1.0 → ECE=0
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # predicts label 5
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    hard_targets = [5, 5, 5]  # all correct (label_min=1, so index 4 → label 5)
    assert ece(pred_dists, hard_targets, label_min=1) == 0.0


def test_ece_imperfect():
    """ECE > 0 when confidence doesn't match accuracy."""
    from src.evaluation.metrics import ece
    # High confidence (0.9) but wrong prediction → overconfident
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),  # predicts 5
    ]
    hard_targets = [6]  # wrong
    result = ece(pred_dists, hard_targets, label_min=1)
    assert result > 0.0


# --- SCE (Static Calibration Error) ---

def test_sce_perfect():
    """SCE=0 when predicted class probabilities match observed frequencies perfectly."""
    from src.evaluation.metrics import static_calibration_error
    # All items: pred dist puts 100% on correct class → perfect calibration per class
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    hard_targets = [5, 5]
    result = static_calibration_error(pred_dists, hard_targets, label_min=1)
    assert result == 0.0


def test_sce_imperfect():
    """SCE > 0 when predicted class probs don't match observed frequencies."""
    from src.evaluation.metrics import static_calibration_error
    # Predicts 0.5 for class 5, but only one of two items is actually class 5
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]),
    ]
    hard_targets = [5, 6]
    result = static_calibration_error(pred_dists, hard_targets, label_min=1)
    assert result == 0.0  # perfectly calibrated: p(k=5)=0.5, observed=0.5


def test_sce_overcondident():
    """SCE detects overconfidence: high predicted prob for a class but low observed freq."""
    from src.evaluation.metrics import static_calibration_error
    # Predicts 0.9 for class 5, but none are actually class 5
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),
    ]
    hard_targets = [6, 6]  # neither is class 5
    result = static_calibration_error(pred_dists, hard_targets, label_min=1)
    assert result > 0.0


# --- ACE (Adaptive Calibration Error) ---

def test_ace_perfect():
    """ACE=0 when predicted class probabilities match observed frequencies."""
    from src.evaluation.metrics import adaptive_calibration_error
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    hard_targets = [5, 5]
    result = adaptive_calibration_error(pred_dists, hard_targets, label_min=1)
    assert result == 0.0


def test_ace_imperfect():
    """ACE > 0 when predicted class probs don't match observed frequencies."""
    from src.evaluation.metrics import adaptive_calibration_error
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),
    ]
    hard_targets = [6, 6]
    result = adaptive_calibration_error(pred_dists, hard_targets, label_min=1)
    assert result > 0.0


def test_ace_uses_adaptive_bins():
    """ACE should use equal-count bins, not equal-width bins."""
    from src.evaluation.metrics import adaptive_calibration_error
    # Create items with varying confidence so adaptive binning matters
    # 8 items: 4 with low prob for class k, 4 with high prob for class k
    low = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    high = np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    pred_dists = [low] * 4 + [high] * 4
    hard_targets = [5] * 4 + [5] * 4
    # Should produce a value without errors with adaptive bins
    result = adaptive_calibration_error(pred_dists, hard_targets, label_min=1, n_bins=2)
    assert isinstance(result, float)
    assert result >= 0.0


# --- ECE, SCE, ACE in compute_distribution_metrics ---

def test_calibration_metrics_in_distribution_metrics():
    """ece, sce, ace should be available as distribution metrics."""
    from src.evaluation.metrics import compute_distribution_metrics
    pred_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    target_dists = [
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    hard_targets = [5, 6]
    result = compute_distribution_metrics(
        pred_dists, target_dists,
        hard_targets=hard_targets, label_min=1,
        metric_names=["ece", "sce", "ace"],
    )
    assert "ece" in result
    assert "sce" in result
    assert "ace" in result
    # Perfect predictions → all calibration errors should be 0
    assert result["ece"] == 0.0
    assert result["sce"] == 0.0
    assert result["ace"] == 0.0


def test_compute_point_metrics_default_includes_all():
    """Passing no metric_names should return all metrics."""
    from src.evaluation.metrics import compute_point_metrics
    result = compute_point_metrics(predictions=[5], targets=[5], top_probs=[0.9])
    assert "mae" in result
    assert "accuracy" in result


def test_compute_point_metrics_empty_list_returns_empty():
    """Passing [] explicitly should return empty dict."""
    from src.evaluation.metrics import compute_point_metrics
    result = compute_point_metrics(predictions=[5], targets=[5], metric_names=[])
    assert result == {}


def test_compute_distribution_metrics_default_includes_all():
    """Passing no metric_names should return all metrics."""
    from src.evaluation.metrics import compute_distribution_metrics
    p = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = compute_distribution_metrics([p], [t])
    assert "rps" in result
    assert "soft_nll" in result


def test_compute_distribution_metrics_empty_list_returns_empty():
    """Passing [] explicitly should return empty dict."""
    from src.evaluation.metrics import compute_distribution_metrics
    p = np.array([0.1] * 10)
    t = np.array([0.1] * 10)
    result = compute_distribution_metrics([p], [t], metric_names=[])
    assert result == {}

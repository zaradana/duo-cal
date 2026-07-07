# src/metrics.py
from __future__ import annotations

import math

import numpy as np

from src.evaluation.losses import manhattan_distance, ranked_probability_score, soft_nll_loss, wasserstein_1, is_unimodal


def mae(predictions: list[int], targets: list[int]) -> float:
    return sum(abs(p - t) for p, t in zip(predictions, targets)) / len(predictions)


def rmse(predictions: list[int], targets: list[int]) -> float:
    mse = sum((p - t) ** 2 for p, t in zip(predictions, targets)) / len(predictions)
    return math.sqrt(mse)


def exact_accuracy(predictions: list[int], targets: list[int]) -> float:
    return sum(p == t for p, t in zip(predictions, targets)) / len(predictions)


def within_1_accuracy(predictions: list[int], targets: list[int]) -> float:
    return sum(abs(p - t) <= 1 for p, t in zip(predictions, targets)) / len(predictions)


def _binned_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int,
    adaptive: bool = False,
) -> float:
    """Shared binning logic for ECE/SCE/ACE.

    Uses (lower, upper] bin boundaries matching Pearce et al.
    (calibration-toolbox). First bin includes 0.

    Args:
        confidences: predicted probabilities to bin on.
        accuracies: binary indicators (correct or not).
        n_bins: number of bins.
        adaptive: if True, use equal-count (quantile) bins; else uniform.
    """
    n = len(confidences)
    if n == 0:
        return 0.0

    if adaptive:
        sorted_indices = np.argsort(confidences)
        bin_n = max(1, n // n_bins)
        bin_boundaries = [0.0]
        for i in range(1, n_bins):
            idx = min(i * bin_n, n - 1)
            bin_boundaries.append(float(confidences[sorted_indices[idx]]))
        bin_boundaries.append(1.0)
        bin_boundaries = np.array(bin_boundaries)
    else:
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    cal_error = 0.0
    for i in range(len(bin_boundaries) - 1):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        bin_size = int(mask.sum())
        if bin_size == 0:
            continue
        bin_conf = float(confidences[mask].mean())
        bin_acc = float(accuracies[mask].mean())
        cal_error += (bin_size / n) * abs(bin_conf - bin_acc)

    return cal_error



def compute_point_metrics(
    predictions: list[int],
    targets: list[int],
    top_probs: list[float] | None = None,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    fns = {
        "mae": lambda: mae(predictions, targets),
        "accuracy": lambda: exact_accuracy(predictions, targets),
        "within_1": lambda: within_1_accuracy(predictions, targets),
        "rmse": lambda: rmse(predictions, targets),
    }
    if metric_names is None:
        names: list[str] = ["mae", "accuracy", "within_1", "rmse"]
    elif metric_names == []:
        return {}
    else:
        names = metric_names
    result = {}
    for name in names:
        if name in fns:
            val = fns[name]()
            if val is not None:
                result[name] = val
    return result


def ece(
    pred_dists: list[np.ndarray],
    hard_targets: list[int],
    label_min: int = 1,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (top-1 confidence).

    For each item, the predicted label is argmax of distribution and confidence
    is the max probability. Bins by confidence using uniform bins with
    (lower, upper] boundaries, compares mean accuracy to mean confidence per bin.

    Follows the convention of Pearce et al. (calibration-toolbox).
    """
    confidences = np.array([float(np.max(d)) for d in pred_dists])
    accuracies = np.array([
        float(int(np.argmax(d)) + label_min == t)
        for d, t in zip(pred_dists, hard_targets)
    ])
    return _binned_calibration_error(confidences, accuracies, n_bins)


def static_calibration_error(
    pred_dists: list[np.ndarray],
    hard_targets: list[int],
    label_min: int = 1,
    n_bins: int = 10,
) -> float:
    """Static Calibration Error (SCE): per-class ECE with uniform bins.

    For each class k, bin items by predicted P(k), compare mean predicted P(k)
    to observed frequency of class k in each bin. Average across all classes.

    Follows Pearce et al. (calibration-toolbox).
    """
    K = len(pred_dists[0])
    target_indices = np.array([t - label_min for t in hard_targets])

    class_errors = []
    for k in range(K):
        class_probs = np.array([float(d[k]) for d in pred_dists])
        class_correct = (target_indices == k).astype(float)
        class_errors.append(
            _binned_calibration_error(class_probs, class_correct, n_bins, adaptive=False)
        )

    return float(np.mean(class_errors))


def adaptive_calibration_error(
    pred_dists: list[np.ndarray],
    hard_targets: list[int],
    label_min: int = 1,
    n_bins: int = 10,
) -> float:
    """Adaptive Calibration Error (ACE): per-class ECE with equal-count bins.

    Same as SCE but uses adaptive (quantile-based) bins so each bin has
    approximately equal number of items.

    Follows Pearce et al. (calibration-toolbox).
    """
    K = len(pred_dists[0])
    target_indices = np.array([t - label_min for t in hard_targets])

    class_errors = []
    for k in range(K):
        class_probs = np.array([float(d[k]) for d in pred_dists])
        class_correct = (target_indices == k).astype(float)
        class_errors.append(
            _binned_calibration_error(class_probs, class_correct, n_bins, adaptive=True)
        )

    return float(np.mean(class_errors))


_CALIBRATION_METRICS = {"ece", "sce", "ace"}


def compute_distribution_metrics(
    pred_dists: list[np.ndarray],
    target_dists: list[np.ndarray],
    hard_targets: list[int] | None = None,
    label_min: int = 1,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    pairwise_fns = {
        "soft_nll": soft_nll_loss,
        "rps": ranked_probability_score,
        "wasserstein_1": wasserstein_1,
        "manhattan": manhattan_distance,
    }
    cal_fns = {
        "ece": ece,
        "sce": static_calibration_error,
        "ace": adaptive_calibration_error,
    }
    if metric_names is None:
        names: list[str] = ["soft_nll", "rps", "wasserstein_1"]
    elif metric_names == []:
        return {}
    else:
        names = metric_names
    n = len(pred_dists)
    result = {}
    for name in names:
        if name in pairwise_fns:
            fn = pairwise_fns[name]
            result[name] = sum(fn(p, t) for p, t in zip(pred_dists, target_dists)) / n
        elif name in cal_fns and hard_targets is not None:
            result[name] = cal_fns[name](pred_dists, hard_targets, label_min=label_min)
        elif name == "unimodality":
            result[name] = sum(1.0 for p in pred_dists if is_unimodal(p)) / n
    return result

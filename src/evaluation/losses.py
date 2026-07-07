# src/losses.py
from __future__ import annotations

import numpy as np


def ranked_probability_score(p: np.ndarray, q: np.ndarray) -> float:
    """Normalized RPS between two distributions over K classes.

    Divides the raw sum of squared CDF differences by K-1 so that
    RPS is in [0, 1] regardless of the number of classes.
    """
    K = len(p)
    cum_p = np.cumsum(p)
    cum_q = np.cumsum(q)
    raw = float(np.sum((cum_p[:-1] - cum_q[:-1]) ** 2))
    return raw / (K - 1) if K > 1 else raw


def wasserstein_1(p: np.ndarray, q: np.ndarray) -> float:
    """Wasserstein-1 (EMD) between two ordinal distributions."""
    cum_p = np.cumsum(p)
    cum_q = np.cumsum(q)
    return float(np.sum(np.abs(cum_p[:-1] - cum_q[:-1])))


def gaussian_smooth(q: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Smooth a distribution with a discrete Gaussian kernel.

    For a one-hot target at score k, this produces a Gaussian centered at k,
    giving partial credit to adjacent scores.
    """
    K = len(q)
    indices = np.arange(K)
    diffs = indices[:, None] - indices[None, :]
    kernel = np.exp(-0.5 * (diffs / sigma) ** 2)
    smoothed = kernel @ q
    smoothed /= smoothed.sum()
    return smoothed


def soft_nll_loss(p: np.ndarray, q: np.ndarray, sigma: float = 1.0, eps: float = 1e-10) -> float:
    """Cross-entropy with Gaussian-smoothed target.

    Smooths the target distribution q with a Gaussian kernel (width sigma)
    so that adjacent ordinal scores receive partial credit.
    """
    q_smooth = gaussian_smooth(q, sigma=sigma)
    return -float(np.sum(q_smooth * np.log(p + eps)))


def cross_entropy_loss(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """Standard cross-entropy: CE(p, q) = -sum(q * log(p + eps)).
    Treats the label space as nominal — no ordinal smoothing.
    """
    return -float(np.sum(q * np.log(p + eps)))


def manhattan_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Manhattan distance between two distributions: sum(|p - q|).
    LeWiDi shared task evaluation metric (Task A: soft label prediction).
    """
    return float(np.sum(np.abs(p - q)))


def sord_encode_hard(y: int, K: int, label_min: int = 1, sigma: float = 1.0) -> np.ndarray:
    """SORD encoding: bell-shaped target centered at true label y.
    target_k = exp(-(y - k)^2 / sigma^2) / Z

    sigma controls the width of the bell: smaller sigma = narrower, larger = wider.
    sigma=1.0 matches the original formula exp(-(y-k)^2).
    """
    classes = np.arange(label_min, label_min + K)
    logits = -(y - classes).astype(float) ** 2 / (sigma * sigma)
    logits = logits - logits.max()
    target = np.exp(logits)
    target /= target.sum()
    return target


def sord_encode_soft(annotator_dist: np.ndarray, K: int, label_min: int = 1, sigma: float = 1.0) -> np.ndarray:
    """SORD encoding from annotator distribution: weighted blend of SORD bells.
    target = sum_j p_j * sord(j, .)
    """
    target = np.zeros(K, dtype=float)
    for j in range(K):
        if annotator_dist[j] > 0:
            bell = sord_encode_hard(label_min + j, K, label_min, sigma=sigma)
            target += annotator_dist[j] * bell
    s = target.sum()
    if s > 0:
        target /= s
    return target


def sord_transform_targets(target_dists: np.ndarray, label_min: int = 1, sigma: float = 1.0) -> np.ndarray:
    """Transform target distributions into SORD-encoded targets.

    For one-hot targets (hard): creates bell-shaped SORD from the peak class.
    For soft targets (annotator distribution): blends SORD bells weighted by annotator probs.
    """
    K = target_dists.shape[1]
    sord_targets = np.zeros_like(target_dists)
    for i in range(len(target_dists)):
        nonzero = np.count_nonzero(target_dists[i])
        if nonzero == 1:
            y = int(np.argmax(target_dists[i])) + label_min
            sord_targets[i] = sord_encode_hard(y, K, label_min, sigma=sigma)
        else:
            sord_targets[i] = sord_encode_soft(target_dists[i], K, label_min, sigma=sigma)
    return sord_targets


def unimodality_penalty(logits: np.ndarray, y: int, label_min: int = 1, t: float = 3.0) -> float:
    """ORCU unimodality penalty from Kim et al. 2024.
    Penalizes logit ordering violations around true label y.
    Uses log-barrier with linear fallback.
    """
    K = len(logits)
    y_idx = y - label_min
    total = 0.0
    threshold = -1.0 / (t * t)
    for k in range(K - 1):
        if k < y_idx:
            r = float(logits[k] - logits[k + 1])
        else:
            r = float(logits[k + 1] - logits[k])
        if r <= threshold:
            total += -1.0 / t * np.log(-r)
        else:
            total += t * r - 1.0 / t * np.log(1.0 / (t * t)) + 1.0 / t
    return total


def is_unimodal(dist: np.ndarray) -> bool:
    """Check if a probability distribution is unimodal.
    Returns True if values increase to one peak then decrease.
    """
    if len(dist) <= 2:
        return True
    increasing = True
    found_peak = False
    for i in range(1, len(dist)):
        if dist[i] > dist[i - 1]:
            if found_peak:
                return False  # increasing after decreasing = bimodal
            increasing = True
        elif dist[i] < dist[i - 1]:
            if increasing:
                found_peak = True
                increasing = False
    return True


LOSS_FUNCTIONS = {
    "rps": ranked_probability_score,
    "wasserstein_1": wasserstein_1,
    "soft_nll": soft_nll_loss,
    "ce": cross_entropy_loss,
}

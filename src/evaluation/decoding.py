# src/decoding.py
from __future__ import annotations

import numpy as np

from src.evaluation.stats import softmax
from src.core.utils import label_logprobs_to_logits


def logprobs_to_distribution(
    label_logprobs: dict[int, float],
    label_min: int,
    label_max: int,
) -> list[float]:
    """Convert label logprobs to a normalized probability distribution.

    Takes raw log-probabilities from model output and returns probabilities.
    The output is a final distribution (not logits) — do NOT pass to
    TemperatureCalibrator, which expects raw logits before softmax.
    """
    logits = label_logprobs_to_logits(label_logprobs, label_min, label_max - label_min + 1)
    probs = softmax(logits)
    return probs.tolist()


def decode_median(dist: list[float], label_min: int = 1) -> int:
    """Smallest k where cumulative p >= 0.5."""
    cumulative = 0.0
    for i, p in enumerate(dist):
        cumulative += p
        if cumulative >= 0.5:
            return label_min + i
    return label_min + len(dist) - 1


def decode_mode(dist: list[float], label_min: int = 1) -> int:
    """Label with highest probability."""
    return label_min + int(np.argmax(dist))


def decode_expected(dist: list[float], label_min: int = 1) -> float:
    """Expected value: sum of k * p(k)."""
    return sum((label_min + i) * p for i, p in enumerate(dist))


def compute_confidence(dist: list[float], label_min: int = 1) -> dict:
    """Compute all per-item confidence outputs."""
    label_max = label_min + len(dist) - 1
    median = decode_median(dist, label_min)
    mode = decode_mode(dist, label_min)
    expected = decode_expected(dist, label_min)

    top_prob = max(dist)

    # Within-1 probability: sum of p for labels within ±1 of median
    within_1 = 0.0
    for i, p in enumerate(dist):
        if abs((label_min + i) - median) <= 1:
            within_1 += p

    # Ordinal variance: sum of (k - expected)^2 * p(k)
    variance = sum(((label_min + i) - expected) ** 2 * p for i, p in enumerate(dist))

    # Central 80% interval (10th to 90th percentile)
    cumulative = 0.0
    lo = label_min
    hi = label_max
    for i, p in enumerate(dist):
        cumulative += p
        if cumulative >= 0.1:
            lo = label_min + i
            break
    cumulative = 0.0
    for i, p in enumerate(dist):
        cumulative += p
        if cumulative >= 0.9:
            hi = label_min + i
            break

    return {
        "pred_median": median,
        "pred_mode": mode,
        "pred_expected": expected,
        "top_prob": top_prob,
        "within_1_prob": within_1,
        "ordinal_variance": variance,
        "central_interval_80": (lo, hi),
    }

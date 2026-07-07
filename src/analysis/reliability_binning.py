"""Bin predicted probabilities for reliability diagrams."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def bin_reliability(
    predictions_path: Path,
    objective: str,
    n_bins: int = 10,
    label_min: int | None = None,
    learning_mode: str | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Compute reliability binning from predictions.jsonl.

    Uses top-1 confidence: for each item, the predicted label is argmax of the
    distribution and confidence is the max probability. Bins by confidence,
    computes empirical accuracy (fraction where argmax == true label) per bin.

    This matches the standard reliability diagram convention (e.g.,
    calibration-toolbox by Pearce et al.).

    If label_min is None, it is inferred from the minimum expert_hard_target
    in the file.
    """
    model_pairs: dict[str, list[tuple[float, bool]]] = {}

    records = []
    with open(predictions_path) as f:
        for line in f:
            pred = json.loads(line)
            if pred.get("calibration_objective") != objective:
                continue
            if learning_mode is not None and pred.get("learning_mode") != learning_mode:
                continue
            records.append(pred)

    if not records:
        return {}

    if label_min is None:
        label_min = min(r["expert_hard_target"] for r in records)

    for pred in records:
        model = pred["model"]
        dist = np.array(pred["pred_distribution"])
        true_label = pred["expert_hard_target"]

        pred_label = int(np.argmax(dist)) + label_min
        confidence = float(np.max(dist))
        correct = pred_label == true_label
        model_pairs.setdefault(model, []).append((confidence, correct))

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = ((bin_boundaries[:-1] + bin_boundaries[1:]) / 2).tolist()

    result = {}
    for model, pairs in model_pairs.items():
        confs = np.array([c for c, _ in pairs])
        corrects = np.array([int(c) for _, c in pairs])

        empirical_freq = []
        mean_confidences = []
        counts = []
        for i in range(n_bins):
            lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
            # (lower, upper] boundaries; first bin includes 0
            if i == 0:
                mask = (confs >= lo) & (confs <= hi)
            else:
                mask = (confs > lo) & (confs <= hi)
            n = int(mask.sum())
            counts.append(n)
            if n > 0:
                empirical_freq.append(float(corrects[mask].mean()))
                mean_confidences.append(float(confs[mask].mean()))
            else:
                empirical_freq.append(0.0)
                mean_confidences.append(bin_centers[i])

        result[model] = {
            "bin_centers": bin_centers,
            "mean_confidences": mean_confidences,
            "empirical_freq": empirical_freq,
            "counts": counts,
        }

    return result

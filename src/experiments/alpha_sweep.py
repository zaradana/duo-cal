"""Alpha sweep: evaluate rps_ce at different blend weights."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from src.core.logger import get_logger
from src.core.utils import label_logprobs_to_logits
from src.data.dataset import EmotionItem
from src.data.schemas import GenerationResult
from src.evaluation.agreement import weighted_cohen_kappa
from src.evaluation.calibration import DirichletCalibrator
from src.evaluation.decoding import decode_median
from src.evaluation.losses import ranked_probability_score, wasserstein_1
from src.evaluation.stats import softmax
from src.pipeline.pipeline import build_distributions

logger = get_logger(__name__)


@dataclass
class AlphaSweepResult:
    model: str
    emotion: str
    alpha: float
    rps: float
    wasserstein_1: float
    kappa: float
    n_unique_modes: int
    mean_top_prob: float
    uncalibrated_modes: int
    uncalibrated_rps: float
    uncalibrated_kappa: float


def run_alpha_sweep(
    items: list[EmotionItem],
    logprobs_results: list[GenerationResult],
    alpha_values: list[float],
    seed: int = 42,
) -> list[AlphaSweepResult]:
    """Sweep alpha from 0 (pure RPS) to 1 (pure CE) for Dirichlet calibration.

    For each alpha:
      1. Fit DirichletCalibrator with objective='rps_ce', rps_ce_alpha=alpha
      2. Evaluate on test items: RPS, W1, diversity metrics
    """
    model_name = logprobs_results[0].model_name if logprobs_results else "unknown"
    emotion = items[0].emotion if items else "unknown"

    # Build logits for val items
    val_indices = [i for i, it in enumerate(items) if it.split == "val"]
    test_indices = [i for i, it in enumerate(items) if it.split == "test"]

    val_logits = []
    val_targets = []
    for idx in val_indices:
        r = logprobs_results[idx]
        if r.label_logprobs:
            val_logits.append(label_logprobs_to_logits(
                r.label_logprobs, label_min=items[idx].label_min, label_k=items[idx].label_k,
            ))
            hard = [0.0] * items[idx].label_k
            hard[items[idx].hard_expert_target() - items[idx].label_min] = 1.0
            val_targets.append(hard)

    if not val_logits:
        logger.warning("No logprobs items in val split")
        return []

    val_logits_arr = np.array(val_logits)
    val_targets_arr = np.array(val_targets)

    # Build test logits for evaluation
    test_logits = []
    test_logit_indices = []
    for idx in test_indices:
        r = logprobs_results[idx]
        if r.label_logprobs:
            test_logits.append(label_logprobs_to_logits(
                r.label_logprobs, label_min=items[idx].label_min, label_k=items[idx].label_k,
            ))
            test_logit_indices.append(idx)

    # Also handle sampling items via pseudo-logits
    item_dists = build_distributions(items, logprobs_results)
    eps = 1e-10

    # Compute uncalibrated baseline for comparison
    label_min = items[test_indices[0]].label_min if test_indices else 1
    label_max = items[test_indices[0]].label_max if test_indices else 10
    K = items[test_indices[0]].label_k if test_indices else 0

    uncal_rps_vals = []
    uncal_preds = []
    for idx in test_indices:
        dist = np.array(item_dists[idx])
        target = np.zeros(K, dtype=float)
        target[items[idx].hard_expert_target() - label_min] = 1.0
        uncal_rps_vals.append(ranked_probability_score(dist, target))
        uncal_preds.append(dist)

    uncal_pred_labels = [decode_median(uncal_preds[i].tolist(), label_min=label_min) for i in range(len(uncal_preds))]
    true_labels = [items[idx].hard_expert_target() for idx in test_indices]
    uncal_kappa = float(weighted_cohen_kappa(uncal_pred_labels, true_labels, label_min, label_max))
    uncal_rps = float(np.mean(uncal_rps_vals)) if uncal_rps_vals else 0.0
    uncal_modes = len(set(np.argmax(np.array(uncal_preds), axis=1)))

    logger.info(f"  uncalibrated baseline: RPS={uncal_rps:.4f}, kappa={uncal_kappa:.3f}, modes={uncal_modes}")

    results = []
    for alpha in alpha_values:
        calibrator = DirichletCalibrator()
        W, b = calibrator.fit(
            val_logits_arr, val_targets_arr,
            objective="rps_ce", rps_ce_alpha=alpha,
        )

        # Apply to all test items
        test_preds = []
        for idx in test_indices:
            r = logprobs_results[idx]
            if r.label_logprobs:
                logits = label_logprobs_to_logits(
                    r.label_logprobs, label_min=items[idx].label_min, label_k=items[idx].label_k,
                )
                cal_dist = calibrator.transform(np.array([logits]), W, b)[0]
            else:
                probs = np.array(item_dists[idx])
                pseudo = np.log(probs + eps)
                cal_dist = calibrator.transform(pseudo.reshape(1, -1), W, b)[0]
            test_preds.append(cal_dist)

        # Evaluate
        rps_vals = []
        w1_vals = []
        for i, idx in enumerate(test_indices):
            target = np.zeros(K, dtype=float)
            target[items[idx].hard_expert_target() - label_min] = 1.0
            rps_vals.append(ranked_probability_score(test_preds[i], target))
            w1_vals.append(wasserstein_1(test_preds[i], target))

        # Agreement: decode median predictions and compute kappa vs expert hard targets
        pred_labels = [decode_median(test_preds[i].tolist(), label_min=label_min) for i in range(len(test_preds))]
        kappa = weighted_cohen_kappa(pred_labels, true_labels, label_min, label_max)

        # Diversity metrics
        pred_arr = np.array(test_preds)
        n_unique = len(set(np.argmax(pred_arr, axis=1)))
        mean_top = float(np.mean(np.max(pred_arr, axis=1)))

        mode_delta = n_unique - uncal_modes
        mode_str = f"modes={n_unique}(Δ{mode_delta:+d})"

        results.append(AlphaSweepResult(
            model=model_name,
            emotion=emotion,
            alpha=alpha,
            rps=float(np.mean(rps_vals)) if rps_vals else 0.0,
            wasserstein_1=float(np.mean(w1_vals)) if w1_vals else 0.0,
            kappa=float(kappa),
            n_unique_modes=n_unique,
            mean_top_prob=mean_top,
            uncalibrated_modes=uncal_modes,
            uncalibrated_rps=uncal_rps,
            uncalibrated_kappa=uncal_kappa,
        ))

        logger.info(f"  alpha={alpha:.2f}: RPS={results[-1].rps:.4f}, kappa={kappa:.3f}, {mode_str}, top_prob={mean_top:.3f}")

    return results


def save_alpha_sweep_results(results: list[AlphaSweepResult], path: Path) -> None:
    """Save results as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")

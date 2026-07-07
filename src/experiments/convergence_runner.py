"""Convergence runner: Experiment A — simulated sampling convergence."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from src.core.logger import get_logger
from src.data.dataset import EmotionItem

logger = get_logger(__name__)
from src.data.schemas import CalibrationConfig, GenerationResult
from src.evaluation.agreement import weighted_cohen_kappa
from src.evaluation.decoding import decode_median, logprobs_to_distribution
from src.evaluation.losses import ranked_probability_score, wasserstein_1, is_unimodal
from src.evaluation.metrics import ece as compute_ece, static_calibration_error as compute_sce, adaptive_calibration_error as compute_ace
from src.experiments.sampling_simulator import draw_empirical_distribution
from src.pipeline.pipeline import build_distributions, calibrate_distributions


@dataclass
class ConvergenceResult:
    model: str
    emotion: str
    n: int
    trial: int
    method: str
    rps: float
    wasserstein_1: float
    mae: float = 0.0
    rmse: float = 0.0
    accuracy: float = 0.0
    within_1: float = 0.0
    kappa: float = 0.0
    ece: float = 0.0
    sce: float = 0.0
    ace: float = 0.0
    unimodality: float = 0.0
    top_prob: float = 0.0
    within_1_prob: float = 0.0
    ordinal_variance: float = 0.0
    interval_width_80: float = 0.0


def run_convergence_experiment(
    items: list[EmotionItem],
    logprobs_results: list[GenerationResult],
    calibration_config: CalibrationConfig,
    n_values: list[int],
    n_trials: int,
    seed: int,
) -> list[ConvergenceResult]:
    """Full Experiment A for one model.

    For each (N, trial):
      1. Replace each item's logprobs dist with simulated P̂_N
      2. Run calibrate_distributions() on simulated results
      3. Evaluate on test items against soft targets
    """
    # Get true distributions from logprobs
    true_dists = build_distributions(items, logprobs_results)
    model_name = logprobs_results[0].model_name if logprobs_results else "unknown"
    emotion = items[0].emotion if items else "unknown"
    test_indices = [i for i, it in enumerate(items) if it.split == "test"]

    all_results: list[ConvergenceResult] = []

    total_iters = len(n_values) * n_trials
    iter_count = 0

    for n in n_values:
        for trial in range(n_trials):
            iter_count += 1
            if trial == 0 or (trial + 1) % 10 == 0:
                logger.info(f"  N={n}, trial {trial+1}/{n_trials} ({iter_count}/{total_iters})")

            # Per-trial RNG for reproducibility independent of N ordering
            trial_rng = np.random.default_rng(seed + trial)

            # Simulate sampling: replace each item's distribution with empirical P̂_N
            simulated_dists = []
            simulated_results = []
            for i, (item, result) in enumerate(zip(items, logprobs_results)):
                true_dist = np.array(true_dists[i])
                if true_dist.sum() > 0:
                    emp_dist = draw_empirical_distribution(true_dist, n, trial_rng)
                else:
                    emp_dist = true_dist
                simulated_dists.append(emp_dist.tolist())

                # Create synthetic GenerationResult with label_logprobs from empirical dist
                eps = 1e-10
                label_logprobs = {}
                for k in range(item.label_k):
                    if emp_dist[k] > 0:
                        label_logprobs[item.label_min + k] = float(np.log(emp_dist[k] + eps))
                simulated_results.append(GenerationResult(
                    model_name=model_name,
                    raw_text=str(np.argmax(emp_dist) + item.label_min),
                    parsed_label=int(np.argmax(emp_dist) + item.label_min),
                    parse_success=True,
                    label_logprobs=label_logprobs if label_logprobs else None,
                    latency_ms=0.0,
                    token_usage=None,
                    raw_response=None,
                ))

            # Calibrate
            per_objective, uncalibrated_dists = calibrate_distributions(
                items, simulated_results, simulated_dists, calibration_config,
            )

            # Evaluate uncalibrated
            metrics = _evaluate_on_test(items, uncalibrated_dists, test_indices)
            all_results.append(ConvergenceResult(
                model=model_name, emotion=emotion,
                n=n, trial=trial, method="uncalibrated",
                **metrics,
            ))

            # Evaluate each calibrated method
            for cal_key, (cal_dists, params, calibrator) in per_objective.items():
                metrics = _evaluate_on_test(items, cal_dists, test_indices)
                all_results.append(ConvergenceResult(
                    model=model_name, emotion=emotion,
                    n=n, trial=trial, method=cal_key,
                    **metrics,
                ))

    return all_results


def _evaluate_on_test(
    items: list[EmotionItem],
    dists: list[list[float]],
    test_indices: list[int],
) -> dict[str, float]:
    """Compute all metrics on test items."""
    if not test_indices:
        return {k: 0.0 for k in [
            "rps", "wasserstein_1", "mae", "rmse", "accuracy", "within_1",
            "kappa", "ece", "sce", "ace", "unimodality",
            "top_prob", "within_1_prob", "ordinal_variance", "interval_width_80",
        ]}

    label_min = items[test_indices[0]].label_min
    label_max = label_min + items[test_indices[0]].label_k - 1
    K = items[test_indices[0]].label_k

    # Per-item metrics
    rps_vals, w1_vals = [], []
    pred_labels, true_labels = [], []
    pred_dists_np = []
    top_probs, w1_probs, ord_vars, intervals = [], [], [], []

    for idx in test_indices:
        pred = np.array(dists[idx])
        pred_dists_np.append(pred)

        # RPS and W1 against hard target (one-hot from median)
        hard_target = np.zeros(K)
        hard_target[items[idx].hard_expert_target() - label_min] = 1.0
        rps_vals.append(ranked_probability_score(pred, hard_target))
        w1_vals.append(wasserstein_1(pred, hard_target))

        # Point predictions
        pred_label = decode_median(dists[idx], label_min)
        true_label = items[idx].hard_expert_target()
        pred_labels.append(pred_label)
        true_labels.append(true_label)

        # Confidence metrics
        top_probs.append(float(np.max(pred)))
        # within-1 probability: sum of mass within 1 of predicted median
        pred_idx = pred_label - label_min
        w1_mass = sum(pred[max(0, pred_idx - 1):min(K, pred_idx + 2)])
        w1_probs.append(float(w1_mass))
        # ordinal variance
        classes = np.arange(label_min, label_min + K)
        mean_pred = float(np.sum(pred * classes))
        ord_vars.append(float(np.sum(pred * (classes - mean_pred) ** 2)))
        # 80% interval
        cum = np.cumsum(pred)
        lo = int(np.searchsorted(cum, 0.1))
        hi = int(np.searchsorted(cum, 0.9))
        intervals.append(float(hi - lo))

    # Point metrics
    mae_val = float(np.mean([abs(p - t) for p, t in zip(pred_labels, true_labels)]))
    rmse_val = float(np.sqrt(np.mean([(p - t) ** 2 for p, t in zip(pred_labels, true_labels)])))
    acc_val = float(np.mean([1.0 if p == t else 0.0 for p, t in zip(pred_labels, true_labels)]))
    w1_acc = float(np.mean([1.0 if abs(p - t) <= 1 else 0.0 for p, t in zip(pred_labels, true_labels)]))

    # Agreement
    kappa = weighted_cohen_kappa(pred_labels, true_labels, label_min, label_max)

    # Calibration
    ece_val = compute_ece(pred_dists_np, true_labels, label_min=label_min)
    sce_val = compute_sce(pred_dists_np, true_labels, label_min=label_min)
    ace_val = compute_ace(pred_dists_np, true_labels, label_min=label_min)

    # Unimodality
    uni_val = float(np.mean([1.0 if is_unimodal(p) else 0.0 for p in pred_dists_np]))

    return {
        "rps": float(np.mean(rps_vals)),
        "wasserstein_1": float(np.mean(w1_vals)),
        "mae": mae_val,
        "rmse": rmse_val,
        "accuracy": acc_val,
        "within_1": w1_acc,
        "kappa": kappa,
        "ece": ece_val,
        "sce": sce_val,
        "ace": ace_val,
        "unimodality": uni_val,
        "top_prob": float(np.mean(top_probs)),
        "within_1_prob": float(np.mean(w1_probs)),
        "ordinal_variance": float(np.mean(ord_vars)),
        "interval_width_80": float(np.mean(intervals)),
    }


def save_convergence_results(results: list[ConvergenceResult], path: Path) -> None:
    """Save results as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")

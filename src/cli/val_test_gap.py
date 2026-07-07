"""CLI handler for val-test loss gap analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.logger import get_logger

logger = get_logger(__name__)


def _compute_duocal_loss(
    logits_arr: np.ndarray,
    sord_targets: np.ndarray,
    hard_labels: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    unimodal_t: float,
    unimodal_lambda: float,
) -> tuple[float, float, float]:
    """Compute the full DUO-Cal loss: CE(softmax(z), P^SORD) + λ·L_uni(z, y).

    Returns (total_loss, sce_loss, uni_loss) as per-item means.
    """
    from src.evaluation.losses import cross_entropy_loss, unimodality_penalty
    from src.evaluation.stats import softmax

    eps = 1e-10
    probs = softmax(logits_arr)
    log_probs = np.log(probs + eps)
    transformed = log_probs @ W.T + b
    preds = softmax(transformed)

    n = len(logits_arr)

    # SCE component: CE against SORD targets
    sce_total = sum(cross_entropy_loss(preds[i], sord_targets[i]) for i in range(n))

    # Unimodality component
    uni_total = sum(
        unimodality_penalty(transformed[i], int(hard_labels[i]), label_min=1, t=unimodal_t)
        for i in range(n)
    )

    sce_mean = sce_total / n
    uni_mean = (unimodal_lambda * uni_total) / n
    total_mean = sce_mean + uni_mean

    return total_mean, sce_mean, uni_mean


def cmd_val_test_gap(args):
    """Compute val vs test DUO-Cal loss gap to assess overfitting."""
    from src.data.dataset import DatasetLoader
    from src.data.cache import InferenceCache
    from src.data.schemas import ExperimentConfig
    from src.evaluation.calibration import DirichletCalibrator
    from src.evaluation.losses import sord_transform_targets, ranked_probability_score, is_unimodal
    from src.evaluation.metrics import ece as compute_ece
    from src.core.utils import label_logprobs_to_logits
    from src.cli.sampling_robustness import _find_prompt_version_in_cache

    exp_config = ExperimentConfig.from_yaml(Path(args.config))
    loader = DatasetLoader(
        emotions_config=Path(exp_config.dataset.emotions_config),
        split_ratio=exp_config.dataset.split_ratio,
        seed=exp_config.dataset.seed,
    )
    cache = InferenceCache()

    objective = args.objective
    target_type = args.target_type

    items = loader.load_emotion(args.dataset)
    K = items[0].label_k if items else 0
    label_min = items[0].label_min if items else 1

    models = [m for m in exp_config.models if m.supports_logprobs]
    if args.model:
        models = [m for m in models if m.name == args.model]

    cal_config = exp_config.calibration

    logger.info(f"Val-test gap: {args.dataset} (K={K}), objective={objective}, target={target_type}")
    logger.info(
        f"{'Model':<25} {'N(v/t)':>8} "
        f"{'ECE v':>7} {'ECE t':>7} {'ΔECE':>7} "
        f"{'RPS v':>7} {'RPS t':>7} {'ΔRPS':>7} "
        f"{'Uni v':>7} {'Uni t':>7} {'ΔUni':>7}"
    )
    logger.info("-" * 110)

    for model_config in models:
        pv = _find_prompt_version_in_cache(cache.cache_dir, model_config.name, args.dataset)
        if not pv:
            continue

        val_logits, val_targets, val_hard = [], [], []
        test_logits, test_targets, test_hard = [], [], []

        for item in items:
            cached = cache.get(model_config.name, args.dataset, pv, item.item_id)
            if not cached or not cached.label_logprobs:
                continue
            logits = label_logprobs_to_logits(cached.label_logprobs, item.label_min, item.label_k)

            if target_type == "soft":
                target = item.soft_expert_target()
            else:
                target = [0.0] * item.label_k
                target[item.hard_expert_target() - item.label_min] = 1.0

            if item.split == "val":
                val_logits.append(logits)
                val_targets.append(target)
                val_hard.append(item.hard_expert_target())
            else:
                test_logits.append(logits)
                test_targets.append(target)
                test_hard.append(item.hard_expert_target())

        if len(val_logits) < 5 or len(test_logits) < 5:
            logger.warning(f"  {model_config.name}: insufficient data (val={len(val_logits)}, test={len(test_logits)})")
            continue

        val_logits_arr = np.array(val_logits)
        val_targets_arr = np.array(val_targets)
        val_hard_arr = np.array(val_hard)
        test_logits_arr = np.array(test_logits)
        test_targets_arr = np.array(test_targets)
        test_hard_arr = np.array(test_hard)

        # Apply SORD transform for SCE objectives
        _sce_objectives = {"sce", "sce_odir", "sce_orcu", "sce_odir_orcu"}
        if objective in _sce_objectives:
            val_targets_fit = sord_transform_targets(val_targets_arr, label_min=label_min, sigma=cal_config.sord_sigma)
            test_targets_sord = sord_transform_targets(test_targets_arr, label_min=label_min, sigma=cal_config.sord_sigma)
        else:
            val_targets_fit = val_targets_arr
            test_targets_sord = test_targets_arr

        # Fit calibrator on val
        cal = DirichletCalibrator()
        W, b = cal.fit(
            val_logits_arr, val_targets_fit, objective=objective,
            hard_labels=val_hard_arr,
            unimodal_t=cal_config.unimodal_t,
            unimodal_lambda=cal_config.unimodal_lambda,
            odir_lambda=cal_config.odir_lambda,
        )

        # Compute full DUO-Cal loss on val and test
        val_total, val_sce, val_uni = _compute_duocal_loss(
            val_logits_arr, val_targets_fit, val_hard_arr, W, b,
            cal_config.unimodal_t, cal_config.unimodal_lambda,
        )
        test_total, test_sce, test_uni = _compute_duocal_loss(
            test_logits_arr, test_targets_sord, test_hard_arr, W, b,
            cal_config.unimodal_t, cal_config.unimodal_lambda,
        )

        # Apply calibrator to val and test
        from src.evaluation.stats import softmax as _softmax
        eps = 1e-10
        val_probs = _softmax(val_logits_arr)
        val_log_probs = np.log(val_probs + eps)
        val_cal = _softmax(val_log_probs @ W.T + b)

        test_probs = _softmax(test_logits_arr)
        test_log_probs = np.log(test_probs + eps)
        test_cal = _softmax(test_log_probs @ W.T + b)

        # ECE
        val_ece = compute_ece(
            [val_cal[i] for i in range(len(val_cal))],
            val_hard.copy(), label_min=label_min,
        )
        test_ece = compute_ece(
            [test_cal[i] for i in range(len(test_cal))],
            test_hard.copy(), label_min=label_min,
        )

        # RPS (against hard targets)
        def _rps_mean(dists, hard_labels):
            vals = []
            for d, h in zip(dists, hard_labels):
                q = np.zeros(len(d))
                q[h - label_min] = 1.0
                vals.append(ranked_probability_score(d, q))
            return float(np.mean(vals))

        val_rps = _rps_mean(val_cal, val_hard)
        test_rps = _rps_mean(test_cal, test_hard)

        # Unimodality rate
        val_uni = float(np.mean([1.0 if is_unimodal(d) else 0.0 for d in val_cal]))
        test_uni = float(np.mean([1.0 if is_unimodal(d) else 0.0 for d in test_cal]))

        ece_gap = test_ece - val_ece
        rps_gap = test_rps - val_rps
        uni_gap = test_uni - val_uni
        logger.info(
            f"  {model_config.name:<23} {len(val_logits):>3}/{len(test_logits):<4} "
            f"{val_ece:>7.3f} {test_ece:>7.3f} {ece_gap:>+7.3f} "
            f"{val_rps:>7.3f} {test_rps:>7.3f} {rps_gap:>+7.3f} "
            f"{val_uni:>7.3f} {test_uni:>7.3f} {uni_gap:>+7.3f}"
        )

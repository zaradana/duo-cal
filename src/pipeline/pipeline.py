"""Pipeline: wires inference → distributions → calibration → decode → metrics."""
from __future__ import annotations

import numpy as np

from src.evaluation.agreement import (
    crowd_expert_agreement,
    crowd_model_agreement,
    expert_expert_agreement,
    expert_model_agreement,
)
from src.evaluation.calibration import DirichletCalibrator, HistogramBinningCalibrator, IsotonicRegressionCalibrator, ScalarBinningCalibrator, TemperatureCalibrator, VectorScalingCalibrator
from src.core.logger import get_logger
from src.core.utils import label_logprobs_to_logits
from src.data.dataset import EmotionItem
from src.evaluation.decoding import compute_confidence, decode_expected, decode_median, decode_mode, logprobs_to_distribution
from src.evaluation.metrics import compute_distribution_metrics, compute_point_metrics
from src.data.schemas import CalibrationConfig, ExperimentConfig, GenerationResult
from src.reporting.reporting import save_calibration_artifact

logger = get_logger(__name__)


def _row_label(objective: str, decoder: str, n_decoders: int) -> str:
    """Build row label: 'rps/mode' if multiple decoders, 'rps' if just one."""
    if n_decoders == 1:
        return objective
    return f"{objective}/{decoder}"


def evaluate_model(
    items: list[EmotionItem],
    results: list[GenerationResult],
    config: ExperimentConfig,
    emotion: str,
    adapter_name: str,
    output_dir=None,
    greedy_results=None,
    cache=None,
    learning_mode: str = "",
) -> tuple[dict[str, dict[str, float]], list[dict], dict[str, list[int]]]:
    """Run calibration + evaluation for one model.

    Returns (model_rows, predictions, per_label_preds).
    """
    mode_suffix = f"/{learning_mode}" if learning_mode else ""
    item_dists = build_distributions(items, results)
    per_objective, uncalibrated_dists = calibrate_distributions(
        items, results, item_dists, config.calibration,
    )

    label_min = items[0].label_min if items else 1
    decoders = config.evaluation.decoders
    performance_metric_names = config.evaluation.performance_metrics
    dist_metric_names = config.evaluation.distribution_metrics
    confidence_metric_names = config.evaluation.confidence_metrics
    n_dec = len(decoders)

    def _decode_expected_rounded(dist, label_min=1):
        return round(decode_expected(dist, label_min))

    decoder_fn = {"median": decode_median, "mode": decode_mode, "expected": _decode_expected_rounded}

    model_rows: dict[str, dict[str, float]] = {}
    all_predictions: list[dict] = []
    per_label_preds: dict[str, list[int]] = {}

    # Greedy baseline row (single-inference, no distribution)
    if config.evaluation.include_greedy and greedy_results is not None:
        greedy_metrics, greedy_preds = evaluate_greedy(
            items, greedy_results, performance_metric_names=performance_metric_names,
            distribution_metric_names=dist_metric_names,
        )
        if greedy_metrics:
            model_rows["greedy" + mode_suffix] = greedy_metrics
            per_label_preds["greedy" + mode_suffix] = greedy_preds

        # Write greedy predictions to JSONL so length/other figures can use them
        for i, item in enumerate(items):
            r = greedy_results[i]
            if item.split != "test" or r is None or not r.parse_success:
                continue
            one_hot = [0.0] * item.label_k
            one_hot[r.parsed_label - item.label_min] = 1.0
            all_predictions.append({
                "item_id": item.item_id,
                "emotion": emotion,
                "model": adapter_name,
                "split": "test",
                "pred_median": r.parsed_label,
                "pred_mode": r.parsed_label,
                "pred_expected": r.parsed_label,
                "top_prob": 1.0,
                "within_1_prob": 1.0,
                "ordinal_variance": 0.0,
                "central_interval_80": [r.parsed_label, r.parsed_label],
                "expert_hard_target": item.hard_expert_target(),
                "expert_soft_target": item.soft_expert_target(),
                "pred_distribution": one_hot,
                "calibration_objective": "greedy",
                "learning_mode": learning_mode,
            })

    # Per-method/objective calibrated rows
    for cal_key, (cal_dists, params, calibrator) in per_objective.items():
        # Extract tau for display: float for temperature/scalar_binning, None for vector_scaling
        tau = params if isinstance(params, float) else None
        per_decoder, predictions = decode_and_evaluate(
            items, cal_dists, tau, emotion, adapter_name,
            decoders=decoders,
            performance_metric_names=performance_metric_names,
            distribution_metric_names=dist_metric_names,
            confidence_metric_names=confidence_metric_names,
        )
        for dec, metrics in per_decoder.items():
            label = _row_label(cal_key, dec, n_dec) + mode_suffix
            model_rows[label] = metrics
            fn = decoder_fn.get(dec, decode_median)
            per_label_preds[label] = [fn(d, label_min=label_min) for d in cal_dists]

        for p in predictions:
            p["calibration_objective"] = cal_key
            p["learning_mode"] = learning_mode
        all_predictions.extend(predictions)

        if output_dir is not None:
            artifact_name = cal_key.replace("/", "_")
            artifact_mode = f"_{learning_mode}" if learning_mode else ""
            save_calibration_artifact(
                path=output_dir / "calibration" / f"{adapter_name}_{emotion}_{artifact_name}{artifact_mode}.json",
                tau=tau,
                objective=cal_key,
                baseline_loss=calibrator.baseline_loss_,
                loss_curve=getattr(calibrator, "loss_curve_", None),
            )

    # Uncalibrated rows
    uncal_per_decoder, uncal_predictions = decode_and_evaluate(
        items, uncalibrated_dists, 1.0, emotion, adapter_name,
        decoders=decoders,
        performance_metric_names=performance_metric_names,
        distribution_metric_names=dist_metric_names,
        confidence_metric_names=confidence_metric_names,
    )
    for dec, metrics in uncal_per_decoder.items():
        label = _row_label("uncalibrated", dec, n_dec) + mode_suffix
        model_rows[label] = metrics
        fn = decoder_fn.get(dec, decode_median)
        per_label_preds[label] = [fn(d, label_min=label_min) for d in uncalibrated_dists]

    for p in uncal_predictions:
        p["calibration_objective"] = "uncalibrated"
        p["learning_mode"] = learning_mode
    all_predictions.extend(uncal_predictions)

    return model_rows, all_predictions, per_label_preds



def build_distributions(
    items: list[EmotionItem],
    results: list[GenerationResult],
) -> list[list[float]]:
    """Convert raw generation results into probability distributions."""
    dists = []
    for item, result in zip(items, results):
        if result.label_logprobs:
            dist = logprobs_to_distribution(
                result.label_logprobs, label_min=item.label_min, label_max=item.label_max,
            )
        else:
            dist = [0.0] * item.label_k
            if result.parsed_label is not None:
                dist[result.parsed_label - item.label_min] = 1.0
        dists.append(dist)
    return dists


def _apply_temperature(
    item_dists: list[list[float]],
    items: list[EmotionItem],
    results: list[GenerationResult],
    calibrator: TemperatureCalibrator,
    tau: float,
    sampling_taus: dict[str, float] | None = None,
) -> list[list[float]]:
    """Apply temperature scaling to all distributions, using logits or pseudo-logits.

    Args:
        sampling_taus: Per-model tau overrides for sampling models.
            If a sampling model's name is in this dict, its tau is used
            instead of the shared logprobs tau.
    """
    logprobs_items = []
    logprobs_indices = []
    for i, result in enumerate(results):
        if result.label_logprobs:
            logprobs_items.append(label_logprobs_to_logits(
                result.label_logprobs, label_min=items[i].label_min, label_k=items[i].label_k,
            ))
            logprobs_indices.append(i)

    calibrated_dists = list(item_dists)  # shallow copy
    logprobs_set = set(logprobs_indices)
    if logprobs_items:
        calibrated = calibrator.transform(np.array(logprobs_items), tau)
        for j, i in enumerate(logprobs_indices):
            calibrated_dists[i] = calibrated[j].tolist()

    # Temperature-scale items WITHOUT logprobs (one-hot or sampling distributions)
    # Convert probabilities to pseudo-logits: z = log(p + eps)
    eps = 1e-10
    sampling_taus = sampling_taus or {}
    for i in range(len(results)):
        if i not in logprobs_set and any(p > 0 for p in item_dists[i]):
            probs = np.array(item_dists[i])
            pseudo_logits = np.log(probs + eps)
            model_tau = sampling_taus.get(results[i].model_name, tau)
            calibrated_dist = calibrator.transform(pseudo_logits.reshape(1, -1), model_tau)
            calibrated_dists[i] = calibrated_dist[0].tolist()

    return calibrated_dists


def _apply_vector_scaling(
    item_dists: list[list[float]],
    items: list[EmotionItem],
    results: list[GenerationResult],
    calibrator: VectorScalingCalibrator,
    w: np.ndarray,
    b: np.ndarray,
) -> list[list[float]]:
    """Apply vector scaling to all distributions, using logits or pseudo-logits."""
    logprobs_items = []
    logprobs_indices = []
    for i, result in enumerate(results):
        if result.label_logprobs:
            logprobs_items.append(label_logprobs_to_logits(
                result.label_logprobs, label_min=items[i].label_min, label_k=items[i].label_k,
            ))
            logprobs_indices.append(i)

    calibrated_dists = list(item_dists)
    logprobs_set = set(logprobs_indices)
    if logprobs_items:
        calibrated = calibrator.transform(np.array(logprobs_items), w, b)
        for j, i in enumerate(logprobs_indices):
            calibrated_dists[i] = calibrated[j].tolist()

    eps = 1e-10
    for i in range(len(results)):
        if i not in logprobs_set and any(p > 0 for p in item_dists[i]):
            probs = np.array(item_dists[i])
            pseudo_logits = np.log(probs + eps)
            calibrated_dist = calibrator.transform(pseudo_logits.reshape(1, -1), w, b)
            calibrated_dists[i] = calibrated_dist[0].tolist()

    return calibrated_dists


def _apply_scalar_binning(
    item_dists: list[list[float]],
    items: list[EmotionItem],
    results: list[GenerationResult],
    calibrator: ScalarBinningCalibrator,
    tau: float,
    sampling_taus: dict[str, float] | None = None,
) -> list[list[float]]:
    """Apply scalar binning (temperature + bin mapping) to all distributions."""
    logprobs_items = []
    logprobs_indices = []
    for i, result in enumerate(results):
        if result.label_logprobs:
            logprobs_items.append(label_logprobs_to_logits(
                result.label_logprobs, label_min=items[i].label_min, label_k=items[i].label_k,
            ))
            logprobs_indices.append(i)

    calibrated_dists = list(item_dists)
    logprobs_set = set(logprobs_indices)
    if logprobs_items:
        calibrated = calibrator.transform(np.array(logprobs_items), tau)
        for j, i in enumerate(logprobs_indices):
            calibrated_dists[i] = calibrated[j].tolist()

    eps = 1e-10
    sampling_taus = sampling_taus or {}
    for i in range(len(results)):
        if i not in logprobs_set and any(p > 0 for p in item_dists[i]):
            probs = np.array(item_dists[i])
            pseudo_logits = np.log(probs + eps)
            model_tau = sampling_taus.get(results[i].model_name, tau)
            calibrated_dist = calibrator.transform(pseudo_logits.reshape(1, -1), model_tau)
            calibrated_dists[i] = calibrated_dist[0].tolist()

    return calibrated_dists


def _apply_histogram_binning(
    item_dists: list[list[float]],
    calibrator: HistogramBinningCalibrator,
) -> list[list[float]]:
    """Apply histogram binning to all distributions."""
    dists_arr = np.array(item_dists)
    calibrated = calibrator.transform(dists_arr)
    return calibrated.tolist()


def _apply_isotonic_regression(
    item_dists: list[list[float]],
    calibrator: IsotonicRegressionCalibrator,
) -> list[list[float]]:
    """Apply isotonic regression to all distributions."""
    dists_arr = np.array(item_dists)
    calibrated = calibrator.transform(dists_arr)
    return calibrated.tolist()


def _apply_dirichlet(
    item_dists: list[list[float]],
    items: list[EmotionItem],
    results: list[GenerationResult],
    calibrator: DirichletCalibrator,
    W: np.ndarray,
    b: np.ndarray,
) -> list[list[float]]:
    """Apply Dirichlet calibration using logits or pseudo-logits."""
    logprobs_items = []
    logprobs_indices = []
    for i, result in enumerate(results):
        if result.label_logprobs:
            logprobs_items.append(label_logprobs_to_logits(
                result.label_logprobs, label_min=items[i].label_min, label_k=items[i].label_k,
            ))
            logprobs_indices.append(i)

    calibrated_dists = list(item_dists)
    logprobs_set = set(logprobs_indices)
    if logprobs_items:
        calibrated = calibrator.transform(np.array(logprobs_items), W, b)
        for j, i in enumerate(logprobs_indices):
            calibrated_dists[i] = calibrated[j].tolist()

    eps = 1e-10
    for i in range(len(results)):
        if i not in logprobs_set and any(p > 0 for p in item_dists[i]):
            probs = np.array(item_dists[i])
            pseudo_logits = np.log(probs + eps)
            calibrated_dist = calibrator.transform(pseudo_logits.reshape(1, -1), W, b)
            calibrated_dists[i] = calibrated_dist[0].tolist()

    return calibrated_dists


def calibrate_distributions(
    items: list[EmotionItem],
    results: list[GenerationResult],
    item_dists: list[list[float]],
    config: CalibrationConfig,
) -> tuple[dict[str, tuple], list[list[float]]]:
    """Fit calibration methods on val split per objective, recalibrate all distributions.

    Returns (per_result, uncalibrated_dists).
    per_result keys: method/objective for soft targets, method/objective/hard for hard targets.
      When single temperature method: objective (soft) or objective/hard.
    per_result values: (calibrated_dists, params, calibrator)
      - temperature: params = tau (float)
      - vector_scaling: params = (w, b) tuple
      - scalar_binning: params = tau (float)
    """
    uncalibrated_dists = [list(d) for d in item_dists]  # deep copy before modification

    val_indices = [i for i, it in enumerate(items) if it.split == "val"]
    val_logits = []
    val_soft_targets = []
    val_hard_targets = []
    val_hard_labels = []
    for idx in val_indices:
        r = results[idx]
        if r.label_logprobs:
            val_logits.append(label_logprobs_to_logits(
                r.label_logprobs, label_min=items[idx].label_min, label_k=items[idx].label_k,
            ))
            val_soft_targets.append(items[idx].soft_expert_target())
            # Hard target as one-hot distribution
            hard = [0.0] * items[idx].label_k
            hard[items[idx].hard_expert_target() - items[idx].label_min] = 1.0
            val_hard_targets.append(hard)
            val_hard_labels.append(items[idx].hard_expert_target())
    val_hard_labels_arr = np.array(val_hard_labels) if val_hard_labels else None

    # Collect all val distributions for distribution-based (non-parametric) methods
    val_dists_for_binning = []
    val_soft_for_binning = []
    val_hard_for_binning = []
    for idx in val_indices:
        dist = item_dists[idx]
        if any(p > 0 for p in dist):
            val_dists_for_binning.append(dist)
            val_soft_for_binning.append(items[idx].soft_expert_target())
            hard = [0.0] * items[idx].label_k
            hard[items[idx].hard_expert_target() - items[idx].label_min] = 1.0
            val_hard_for_binning.append(hard)

    if not val_logits and not val_dists_for_binning:
        return {}, uncalibrated_dists

    if val_logits:
        val_logits_arr = np.array(val_logits)
        target_arrays = {
            "soft": np.array(val_soft_targets),
            "hard": np.array(val_hard_targets),
        }
    else:
        val_logits_arr = None
        target_arrays = None

    if val_dists_for_binning:
        binning_target_arrays = {
            "soft": np.array(val_soft_for_binning),
            "hard": np.array(val_hard_for_binning),
        }
        val_dists_arr = np.array(val_dists_for_binning)
    else:
        binning_target_arrays = None
        val_dists_arr = None

    # Collect per-model pseudo-logits for sampling models on val split
    sampling_val: dict[str, dict] = {}  # model -> {logits, soft_targets, hard_targets}
    eps = 1e-10
    for idx in val_indices:
        r = results[idx]
        if r.label_logprobs:
            continue  # logprobs model, handled above
        item = items[idx]
        probs = np.array(item_dists[idx])
        if not any(p > 0 for p in probs):
            continue
        pseudo = np.log(probs + eps)
        if r.model_name not in sampling_val:
            sampling_val[r.model_name] = {"logits": [], "soft": [], "hard": []}
        sampling_val[r.model_name]["logits"].append(pseudo)
        sampling_val[r.model_name]["soft"].append(item.soft_expert_target())
        hard = [0.0] * item.label_k
        hard[item.hard_expert_target() - item.label_min] = 1.0
        sampling_val[r.model_name]["hard"].append(hard)

    methods = config.methods
    target_types = config.target_types
    use_plain_keys = len(methods) == 1 and methods[0] == "temperature"
    non_parametric = {"histogram_binning", "isotonic_regression"}
    _sce_objectives = {"sce", "sce_odir", "sce_orcu", "sce_odir_orcu"}

    # Pre-compute SORD-encoded targets for SCE objectives
    sord_target_arrays: dict[str, np.ndarray] | None = None
    if target_arrays is not None and any(o in _sce_objectives for o in config.objectives):
        from src.evaluation.losses import sord_transform_targets
        sord_target_arrays = {
            tt: sord_transform_targets(target_arrays[tt], label_min=1, sigma=config.sord_sigma)
            for tt in target_types
        }

    per_result: dict[str, tuple] = {}
    for method in methods:
        # Non-parametric methods don't optimize an objective — run once per target_type
        if method in non_parametric:
            method_objectives = [config.objectives[0]]
        else:
            method_objectives = config.objectives

        for objective in method_objectives:
            for target_type in target_types:
                if method in non_parametric:
                    key = f"{method}/{target_type}"
                else:
                    base_key = objective if use_plain_keys else f"{method}/{objective}"
                    key = f"{base_key}/{target_type}"

                if method in {"temperature", "vector_scaling", "scalar_binning", "dirichlet"} and val_logits_arr is None:
                    logger.warning(f"Skipping {method}: no logprobs items in val split")
                    continue

                if method in {"temperature", "vector_scaling", "scalar_binning", "dirichlet"}:
                    if objective in _sce_objectives and sord_target_arrays is not None:
                        val_target_dists = sord_target_arrays[target_type]
                    else:
                        val_target_dists = target_arrays[target_type]

                if method == "temperature":
                    calibrator = TemperatureCalibrator(tau_config=config.tau_search)
                    tau = calibrator.fit(
                        val_logits_arr, val_target_dists,
                        objective=objective, soft_nll_sigma=config.soft_nll_sigma,
                    )
                    sampling_taus = _fit_sampling_taus(
                        sampling_val, target_type, objective, config,
                    )
                    cal_dists = _apply_temperature(
                        item_dists, items, results, calibrator, tau,
                        sampling_taus=sampling_taus,
                    )
                    per_result[key] = (cal_dists, tau, calibrator)

                elif method == "vector_scaling":
                    calibrator = VectorScalingCalibrator()
                    w, b = calibrator.fit(
                        val_logits_arr, val_target_dists,
                        objective=objective, soft_nll_sigma=config.soft_nll_sigma,
                        l2_lambda=config.l2_lambda,
                        rps_ce_alpha=config.rps_ce_alpha,
                        l1_lambda=config.l1_lambda,
                        odir_lambda=config.odir_lambda,
                        hard_labels=val_hard_labels_arr,
                        unimodal_t=config.unimodal_t,
                        unimodal_lambda=config.unimodal_lambda,
                    )
                    cal_dists = _apply_vector_scaling(item_dists, items, results, calibrator, w, b)
                    per_result[key] = (cal_dists, (w, b), calibrator)

                elif method == "scalar_binning":
                    calibrator = ScalarBinningCalibrator(
                        tau_config=config.tau_search,
                        n_bins=config.scalar_binning_n_bins,
                    )
                    tau = calibrator.fit(
                        val_logits_arr, val_target_dists,
                        objective=objective, soft_nll_sigma=config.soft_nll_sigma,
                    )
                    sampling_taus = _fit_sampling_taus(
                        sampling_val, target_type, objective, config,
                    )
                    cal_dists = _apply_scalar_binning(
                        item_dists, items, results, calibrator, tau,
                        sampling_taus=sampling_taus,
                    )
                    per_result[key] = (cal_dists, tau, calibrator)

                elif method == "histogram_binning":
                    if val_dists_arr is None:
                        logger.warning("Skipping histogram_binning: no distributions in val split")
                        continue
                    calibrator = HistogramBinningCalibrator(
                        n_bins=config.histogram_binning_n_bins,
                    )
                    calibrator.fit(
                        val_dists_arr, binning_target_arrays[target_type],
                    )
                    cal_dists = _apply_histogram_binning(item_dists, calibrator)
                    per_result[key] = (cal_dists, None, calibrator)

                elif method == "isotonic_regression":
                    if val_dists_arr is None:
                        logger.warning("Skipping isotonic_regression: no distributions in val split")
                        continue
                    calibrator = IsotonicRegressionCalibrator()
                    calibrator.fit(
                        val_dists_arr, binning_target_arrays[target_type],
                    )
                    cal_dists = _apply_isotonic_regression(item_dists, calibrator)
                    per_result[key] = (cal_dists, None, calibrator)

                elif method == "dirichlet":
                    calibrator = DirichletCalibrator()
                    W, b = calibrator.fit(
                        val_logits_arr, val_target_dists,
                        objective=objective, soft_nll_sigma=config.soft_nll_sigma,
                        l2_lambda=config.l2_lambda,
                        rps_ce_alpha=config.rps_ce_alpha,
                        l1_lambda=config.l1_lambda,
                        odir_lambda=config.odir_lambda,
                        hard_labels=val_hard_labels_arr,
                        unimodal_t=config.unimodal_t,
                        unimodal_lambda=config.unimodal_lambda,
                    )
                    cal_dists = _apply_dirichlet(item_dists, items, results, calibrator, W, b)
                    per_result[key] = (cal_dists, (W, b), calibrator)


    return per_result, uncalibrated_dists


def _fit_sampling_taus(
    sampling_val: dict[str, dict],
    target_type: str,
    objective: str,
    config: CalibrationConfig,
) -> dict[str, float]:
    """Fit a separate tau for each sampling model using its val-split pseudo-logits."""
    sampling_taus: dict[str, float] = {}
    for model_name, data in sampling_val.items():
        if not data["logits"]:
            continue
        logits_arr = np.array(data["logits"])
        targets_arr = np.array(data[target_type])
        cal = TemperatureCalibrator(tau_config=config.tau_search)
        model_tau = cal.fit(
            logits_arr, targets_arr,
            objective=objective, soft_nll_sigma=config.soft_nll_sigma,
        )
        sampling_taus[model_name] = model_tau
        logger.info(f"Sampling model {model_name}: fitted tau={model_tau:.4f} ({objective}/{target_type})")
    return sampling_taus



def evaluate_greedy(
    items: list[EmotionItem],
    greedy_results: list[GenerationResult | None],
    performance_metric_names: list[str] | None = None,
    distribution_metric_names: list[str] | None = None,
) -> tuple[dict[str, float], list[int | None]]:
    """Evaluate greedy (single-inference) predictions on test split.

    Returns (metrics_dict, predictions_per_item) where predictions_per_item
    is aligned with the full items list (None for non-test or missing items).
    """
    test_preds = []
    test_targets = []
    test_pred_dists = []
    test_target_dists = []
    all_preds: list[int | None] = []

    for i, item in enumerate(items):
        r = greedy_results[i]
        if item.split == "test" and r is not None and r.parse_success:
            test_preds.append(r.parsed_label)
            test_targets.append(item.hard_expert_target())
            all_preds.append(r.parsed_label)
            # One-hot distribution from the greedy parsed label
            one_hot = [0.0] * item.label_k
            one_hot[r.parsed_label - item.label_min] = 1.0
            test_pred_dists.append(np.array(one_hot))
            hard_one_hot = np.zeros(item.label_k)
            hard_one_hot[item.hard_expert_target() - item.label_min] = 1.0
            test_target_dists.append(hard_one_hot)
        else:
            all_preds.append(None)

    if not test_preds:
        return {}, all_preds

    label_min = items[0].label_min if items else 1

    metrics = compute_point_metrics(
        test_preds, test_targets, top_probs=None,
        metric_names=performance_metric_names,
    )

    # Distribution metrics: one-hot prediction vs expert target distribution
    dist = compute_distribution_metrics(
        test_pred_dists, test_target_dists,
        hard_targets=test_targets, label_min=label_min,
        metric_names=distribution_metric_names,
    )
    metrics.update(dist)

    return metrics, all_preds


_ALL_CONFIDENCE = {"top_prob", "within_1_prob", "ordinal_variance", "interval_width_80"}


def decode_and_evaluate(
    items: list[EmotionItem],
    item_dists: list[list[float]],
    tau: float | None,
    emotion: str,
    model_name: str,
    decoders: list[str] | None = None,
    performance_metric_names: list[str] | None = None,
    distribution_metric_names: list[str] | None = None,
    confidence_metric_names: list[str] | None = None,
) -> tuple[dict[str, dict[str, float]], list[dict]]:
    """Decode on test split and compute metrics.

    Returns (per_decoder_metrics, predictions_list).
    per_decoder_metrics: {decoder_name: {metric: value}}
    """
    decoders = decoders or ["median"]
    decoder_key = {"median": "pred_median", "mode": "pred_mode", "expected": "pred_expected"}

    test_indices = [i for i, it in enumerate(items) if it.split == "test"]
    # Pre-compute confidence and targets for all test items
    test_confs = []
    test_targets = []
    test_pred_dists = []
    test_target_dists = []
    predictions = []

    for idx in test_indices:
        conf = compute_confidence(item_dists[idx], label_min=items[idx].label_min)
        test_confs.append(conf)
        test_targets.append(items[idx].hard_expert_target())
        test_pred_dists.append(np.array(item_dists[idx]))
        # Use one-hot hard target for RPS/W1 evaluation (consistent across hard/soft methods)
        hard_one_hot = np.zeros(items[idx].label_k)
        hard_one_hot[items[idx].hard_expert_target() - items[idx].label_min] = 1.0
        test_target_dists.append(hard_one_hot)

        predictions.append({
            "item_id": items[idx].item_id,
            "emotion": emotion,
            "model": model_name,
            "split": "test",
            **conf,
            "expert_hard_target": items[idx].hard_expert_target(),
            "expert_soft_target": items[idx].soft_expert_target(),
            "pred_distribution": item_dists[idx],
        })

    if not test_confs:
        return {}, predictions

    # Distribution metrics are the same for all decoders — compute once
    label_min = items[test_indices[0]].label_min if test_indices else 1
    dist = compute_distribution_metrics(
        test_pred_dists, test_target_dists,
        hard_targets=test_targets, label_min=label_min,
        metric_names=distribution_metric_names,
    )
    top_probs = [max(item_dists[idx]) for idx in test_indices]

    # Aggregate confidence metrics across test items
    n_test = len(test_confs)
    conf_include = set(confidence_metric_names) if confidence_metric_names is not None else _ALL_CONFIDENCE

    confidence_agg: dict[str, float] = {}
    if "top_prob" in conf_include:
        confidence_agg["top_prob"] = sum(c["top_prob"] for c in test_confs) / n_test
    if "within_1_prob" in conf_include:
        confidence_agg["within_1_prob"] = sum(c["within_1_prob"] for c in test_confs) / n_test
    if "ordinal_variance" in conf_include:
        confidence_agg["ordinal_variance"] = sum(c["ordinal_variance"] for c in test_confs) / n_test
    if "interval_width_80" in conf_include:
        confidence_agg["interval_width_80"] = sum(
            c["central_interval_80"][1] - c["central_interval_80"][0]
            for c in test_confs
        ) / n_test

    per_decoder: dict[str, dict[str, float]] = {}
    for dec in decoders:
        key = decoder_key.get(dec)
        if key is None:
            continue
        preds = [round(c[key]) for c in test_confs]
        point = compute_point_metrics(
            preds, test_targets, top_probs=top_probs,
            metric_names=performance_metric_names,
        )

        per_decoder[dec] = {**point, **dist, **confidence_agg, "tau": tau}

    return per_decoder, predictions


def _build_expert_matrix(
    items: list[EmotionItem],
    test_indices: list[int],
) -> tuple[list[str], np.ndarray, int, int]:
    """Return (expert_names, expert_matrix, label_min, label_max) for test_indices."""
    expert_names = sorted({
        e for idx in test_indices for e in items[idx].expert_ratings.keys()
    })
    label_min = items[test_indices[0]].label_min
    label_max = items[test_indices[0]].label_max
    matrix = np.array([
        [items[idx].expert_ratings.get(e, np.nan) for e in expert_names]
        for idx in test_indices
    ], dtype=float)
    return expert_names, matrix, label_min, label_max


def run_baseline_agreement(
    items: list[EmotionItem],
) -> dict:
    """Compute dataset-level agreement: expert-expert and crowd-expert.

    These are independent of any model predictions and should be computed once
    per emotion, not repeated per calibration method.
    """
    test_indices = [i for i, it in enumerate(items) if it.split == "test"]
    if not test_indices:
        return {}

    expert_names, expert_matrix, label_min, label_max = _build_expert_matrix(items, test_indices)
    if not expert_names:
        return {}

    result: dict = {}

    if len(expert_names) >= 2:
        result["expert_expert"] = expert_expert_agreement(
            expert_matrix, label_min=label_min, label_max=label_max,
        )

    has_crowd = any(items[idx].crowd_ratings for idx in test_indices)
    if has_crowd:
        crowd_names = sorted(
            {rater for idx in test_indices for rater in items[idx].crowd_ratings}
        )
        crowd_matrix = np.full((len(test_indices), len(crowd_names)), np.nan)
        for j, idx in enumerate(test_indices):
            for c, rater in enumerate(crowd_names):
                rating = items[idx].crowd_ratings.get(rater)
                if rating is not None:
                    crowd_matrix[j, c] = rating
        result["crowd_expert"] = crowd_expert_agreement(
            crowd_matrix, expert_matrix, label_min=label_min, label_max=label_max,
        )

    return result


def run_model_agreement(
    items: list[EmotionItem],
    model_predictions: dict[str, list[int | None]],
) -> dict:
    """Compute per-model agreement: expert-model and crowd-model.

    Args:
        items: all items (val + test)
        model_predictions: {model_name: [pred_per_item]} aligned with items list.
            None values (e.g. from greedy baseline) are filtered out.
    """
    test_indices = [i for i, it in enumerate(items) if it.split == "test"]
    if not test_indices:
        return {}

    # Filter out test indices where any model has a None prediction
    for all_preds in model_predictions.values():
        test_indices = [i for i in test_indices if all_preds[i] is not None]
    if not test_indices:
        return {}

    expert_names, expert_matrix, label_min, label_max = _build_expert_matrix(items, test_indices)
    if not expert_names:
        return {}

    result: dict = {}

    result["expert_model"] = {}
    for model_name, all_preds in model_predictions.items():
        test_preds = [all_preds[i] for i in test_indices]
        result["expert_model"][model_name] = expert_model_agreement(
            expert_matrix, test_preds, label_min=label_min, label_max=label_max,
        )

    has_crowd = any(items[idx].crowd_ratings for idx in test_indices)
    if has_crowd:
        crowd_names = sorted(
            {rater for idx in test_indices for rater in items[idx].crowd_ratings}
        )
        crowd_matrix = np.full((len(test_indices), len(crowd_names)), np.nan)
        for j, idx in enumerate(test_indices):
            for c, rater in enumerate(crowd_names):
                rating = items[idx].crowd_ratings.get(rater)
                if rating is not None:
                    crowd_matrix[j, c] = rating
        result["crowd_model"] = {}
        for model_name, all_preds in model_predictions.items():
            test_preds = [all_preds[i] for i in test_indices]
            result["crowd_model"][model_name] = crowd_model_agreement(
                crowd_matrix, test_preds, label_min=label_min, label_max=label_max,
            )

    return result

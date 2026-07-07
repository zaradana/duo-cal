# src/evaluation/compare.py
"""Statistical comparison of evaluation conditions (zero/few-shot, soft/hard, calibrated/uncalibrated, small/large)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from src.core.logger import get_logger
from src.evaluation.agreement import weighted_cohen_kappa, spearman_with_ci, krippendorff_alpha_ordinal
from src.evaluation.losses import ranked_probability_score, wasserstein_1 as wasserstein_1_loss
from src.evaluation.metrics import (
    ece as compute_ece,
    static_calibration_error as compute_sce,
    adaptive_calibration_error as compute_ace,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Parsing & per-item metrics
# ---------------------------------------------------------------------------

def parse_objective(calibration_objective: str) -> dict:
    """Parse calibration_objective string into components.

    Handles: 'greedy', 'uncalibrated', 'rps/hard' (2-seg), 'temperature/rps/hard' (3-seg).
    """
    if calibration_objective in ("greedy", "uncalibrated"):
        return {"method": None, "loss": None, "target_type": None, "is_calibrated": False}
    parts = calibration_objective.split("/")
    if len(parts) == 2:
        return {"method": None, "loss": parts[0], "target_type": parts[1], "is_calibrated": True}
    if len(parts) == 3:
        return {"method": parts[0], "loss": parts[1], "target_type": parts[2], "is_calibrated": True}
    raise ValueError(f"Unexpected calibration_objective format: {calibration_objective}")


def _get_pred_val(pred: dict) -> int:
    """Extract point prediction, falling back through pred_median -> pred_mode -> pred_expected."""
    for field in ("pred_median", "pred_mode", "pred_expected"):
        val = pred.get(field)
        if val is not None:
            return val
    raise ValueError(f"No pred_median/mode/expected in record {pred.get('item_id')}")


def compute_item_metric(pred: dict, metric: str) -> float:
    """Compute per-item metric for paired comparison.

    Point metrics: mae, rmse (squared error per item), accuracy, within_1.
    Distribution metrics: rps, wasserstein_1 — always evaluated against
    the soft expert target (empirical annotator distribution).
    """
    if metric == "mae":
        return float(abs(_get_pred_val(pred) - pred["expert_hard_target"]))
    if metric == "rmse":
        diff = _get_pred_val(pred) - pred["expert_hard_target"]
        return float(diff * diff)
    if metric == "accuracy":
        return 1.0 if _get_pred_val(pred) == pred["expert_hard_target"] else 0.0
    if metric == "within_1":
        return 1.0 if abs(_get_pred_val(pred) - pred["expert_hard_target"]) <= 1 else 0.0
    if metric == "rps":
        p = np.array(pred["pred_distribution"])
        K = len(p)
        q = np.zeros(K)
        q[pred["expert_hard_target"] - 1] = 1.0
        return ranked_probability_score(p, q)
    if metric == "wasserstein_1":
        p = np.array(pred["pred_distribution"])
        K = len(p)
        q = np.zeros(K)
        q[pred["expert_hard_target"] - 1] = 1.0
        return wasserstein_1_loss(p, q)
    if metric == "unimodality":
        from src.evaluation.losses import is_unimodal
        dist = np.array(pred["pred_distribution"])
        return 1.0 if is_unimodal(dist) else 0.0
    if metric == "top_prob":
        return float(pred["top_prob"])
    if metric == "within_1_prob":
        return float(pred["within_1_prob"])
    if metric == "ordinal_variance":
        return float(pred["ordinal_variance"])
    if metric == "interval_width_80":
        interval = pred["central_interval_80"]
        return float(interval[1] - interval[0])
    raise ValueError(f"Unknown metric: {metric}")


# Metrics that must be computed across a group of items, not per-item.
AGGREGATE_METRICS = {"kappa", "spearman", "alpha", "ece", "sce", "ace"}


def compute_group_metric(preds: list[dict], metric: str) -> float:
    """Compute an aggregate metric over a group of predictions.

    Agreement: kappa, spearman, alpha.
    Calibration: ece, sce, ace.
    """
    if metric == "kappa":
        a = [_get_pred_val(p) for p in preds]
        b = [p["expert_hard_target"] for p in preds]
        K = len(preds[0]["pred_distribution"])
        return weighted_cohen_kappa(a, b, label_min=1, label_max=K)
    if metric == "spearman":
        a = [float(_get_pred_val(p)) for p in preds]
        b = [float(p["expert_hard_target"]) for p in preds]
        result = spearman_with_ci(a, b)
        return result["rho"]
    if metric == "alpha":
        a = [float(_get_pred_val(p)) for p in preds]
        b = [float(p["expert_hard_target"]) for p in preds]
        matrix = np.array([a, b]).T
        return krippendorff_alpha_ordinal(matrix)
    if metric == "ece":
        dists = [np.array(p["pred_distribution"]) for p in preds]
        targets = [p["expert_hard_target"] for p in preds]
        return compute_ece(dists, targets, label_min=1)
    if metric == "sce":
        dists = [np.array(p["pred_distribution"]) for p in preds]
        targets = [p["expert_hard_target"] for p in preds]
        return compute_sce(dists, targets, label_min=1)
    if metric == "ace":
        dists = [np.array(p["pred_distribution"]) for p in preds]
        targets = [p["expert_hard_target"] for p in preds]
        return compute_ace(dists, targets, label_min=1)
    raise ValueError(f"Unknown aggregate metric: {metric}")


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def wilcoxon_test(values_a: np.ndarray, values_b: np.ndarray) -> dict:
    """Run Wilcoxon signed-rank test on paired values.

    Returns dict with statistic, p_value, mean_a, mean_b, mean_diff, median_diff, n.
    If all differences are zero, returns p_value=1.0 without running the test.
    """
    diff = values_a - values_b
    n = len(diff)
    mean_a = float(np.mean(values_a))
    mean_b = float(np.mean(values_b))
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))

    if np.all(diff == 0):
        return {
            "statistic": 0.0, "p_value": 1.0,
            "mean_a": mean_a, "mean_b": mean_b,
            "mean_diff": mean_diff, "median_diff": median_diff, "n": n,
        }

    stat, p = scipy_stats.wilcoxon(values_a, values_b)
    return {
        "statistic": float(stat), "p_value": float(p),
        "mean_a": mean_a, "mean_b": mean_b,
        "mean_diff": mean_diff, "median_diff": median_diff, "n": n,
    }


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[float]:
    """Apply Holm-Bonferroni correction. Returns adjusted p-values in original order."""
    if not p_values:
        return []
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        corrected = min(p * (m - rank), 1.0)
        corrected = max(corrected, prev)  # enforce monotonicity
        adjusted[orig_idx] = corrected
        prev = corrected
    return adjusted


def _sig_marker(p: float) -> str:
    """Return significance marker for adjusted p-value."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _apply_holm(rows: list[dict], alpha: float) -> None:
    """Apply Holm-Bonferroni correction to rows in-place."""
    if rows:
        raw_ps = [r["p_value"] for r in rows]
        adj_ps = holm_bonferroni(raw_ps, alpha)
        for row, adj_p in zip(rows, adj_ps):
            row["p_adjusted"] = adj_p
            row["sig"] = _sig_marker(adj_p)


# ---------------------------------------------------------------------------
# Loading & filtering
# ---------------------------------------------------------------------------

def load_predictions(run_dir: Path) -> list[dict]:
    """Load predictions.jsonl from a run directory.

    Multi-emotion: detects subdirectories with predictions.jsonl (excluding 'combined/'),
    concatenates all. Single-emotion: loads the one file.
    """
    subdirs = sorted([
        d for d in run_dir.iterdir()
        if d.is_dir() and d.name != "combined" and (d / "predictions.jsonl").exists()
    ]) if run_dir.is_dir() else []

    if subdirs:
        predictions = []
        for subdir in subdirs:
            predictions.extend(_read_jsonl(subdir / "predictions.jsonl"))
        logger.info(f"Loaded predictions from {len(subdirs)} emotion subdirs: {[d.name for d in subdirs]}")
        return predictions

    single = run_dir / "predictions.jsonl"
    if single.exists():
        predictions = _read_jsonl(single)
        logger.info(f"Loaded {len(predictions)} predictions from {single}")
        return predictions

    raise FileNotFoundError(f"No predictions.jsonl found in {run_dir}")


_REQUIRED_FIELDS = {"item_id", "model", "calibration_objective", "learning_mode"}


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts with field validation."""
    records = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = _REQUIRED_FIELDS - record.keys()
            if missing:
                raise ValueError(f"{path}:{lineno}: missing fields {missing}")
            records.append(record)
    return records


def filter_predictions(
    predictions: list[dict],
    *,
    calibration: str | None = None,
    objective: str | None = None,
    target_type: str | None = None,
    learning_mode: str | None = None,
) -> list[dict]:
    """Filter predictions by calibration method, loss objective, target type, and/or learning mode.

    Each filter is optional. If None, all values for that dimension are included.
    """
    filtered = predictions
    if learning_mode is not None:
        filtered = [p for p in filtered if p["learning_mode"] == learning_mode]
    if calibration is not None or objective is not None or target_type is not None:
        result = []
        for p in filtered:
            parsed = parse_objective(p["calibration_objective"])
            if calibration is not None and parsed["method"] != calibration:
                continue
            if objective is not None and parsed["loss"] != objective:
                continue
            if target_type is not None and parsed["target_type"] != target_type:
                continue
            result.append(p)
        filtered = result
    return filtered


# ---------------------------------------------------------------------------
# Pairing helpers
# ---------------------------------------------------------------------------

def _item_key(pred: dict) -> tuple:
    """Build a unique item key, incorporating emotion if present for multi-emotion safety."""
    emotion = pred.get("emotion", "")
    return (emotion, pred["item_id"])


def _pair_and_test(
    preds_a: list[dict],
    preds_b: list[dict],
    metric: str,
) -> dict | None:
    """Pair predictions by (emotion, item_id), compute metrics, run Wilcoxon test.

    For aggregate metrics (kappa, spearman, alpha, ece, sce, ace), predictions are
    grouped by (model, dataset) and the metric is computed once per group, then
    Wilcoxon is run on those group-level values.

    Returns test result dict or None if no valid pairs.
    """
    if metric in AGGREGATE_METRICS:
        # Group by (model, dataset) and compute one aggregate value per group
        groups_a: dict[tuple, list[dict]] = defaultdict(list)
        groups_b: dict[tuple, list[dict]] = defaultdict(list)
        for p in preds_a:
            groups_a[(p["model"], p.get("emotion", ""))].append(p)
        for p in preds_b:
            groups_b[(p["model"], p.get("emotion", ""))].append(p)
        common_keys = sorted(set(groups_a) & set(groups_b))
        if len(common_keys) < 3:
            return None
        vals_a = np.array([compute_group_metric(groups_a[k], metric) for k in common_keys])
        vals_b = np.array([compute_group_metric(groups_b[k], metric) for k in common_keys])
        return wilcoxon_test(vals_a, vals_b)

    by_id_a = {_item_key(p): p for p in preds_a}
    by_id_b = {_item_key(p): p for p in preds_b}
    common_ids = sorted(set(by_id_a) & set(by_id_b))
    if len(common_ids) < 3:
        return None
    if len(common_ids) < 10:
        logger.warning(f"Only {len(common_ids)} paired items — low statistical power")
    vals_a = np.array([compute_item_metric(by_id_a[i], metric) for i in common_ids])
    vals_b = np.array([compute_item_metric(by_id_b[i], metric) for i in common_ids])
    return wilcoxon_test(vals_a, vals_b)


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

def compare_zero_few(
    predictions: list[dict],
    models_by_size: dict[str, list[str]],
    metric: str,
    alpha: float = 0.05,
) -> list[dict]:
    """Compare zero-shot vs few-shot for each (model, calibration_objective).

    Predictions should already be filtered by calibration/objective/target_type.
    """
    index: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for p in predictions:
        index[(p["model"], p["calibration_objective"], p["learning_mode"])].append(p)

    model_to_group = _model_to_group(models_by_size)

    rows = []
    model_obj_pairs = {(m, co) for m, co, lm in index}
    for model, cal_obj in sorted(model_obj_pairs):
        zero_key = (model, cal_obj, "zero")
        few_key = (model, cal_obj, "few")
        if zero_key not in index or few_key not in index:
            continue
        result = _pair_and_test(index[zero_key], index[few_key], metric)
        if result is None:
            continue
        rows.append({"group": model_to_group.get(model, "unknown"), "model": model,
                      "objective": cal_obj, **result})

    _apply_holm(rows, alpha)

    # Pooled rows
    pooled = _pooled_two_conditions(index, models_by_size, metric, alpha,
                                     condition_key="learning_mode", val_a="zero", val_b="few")
    rows.extend(pooled)
    rows.sort(key=lambda r: (r["group"], r["model"] == "[pooled]", r["model"], r["objective"]))
    return rows


def compare_soft_hard(
    predictions: list[dict],
    models_by_size: dict[str, list[str]],
    metric: str,
    alpha: float = 0.05,
) -> list[dict]:
    """Compare soft vs hard target types for calibrated objectives.

    Predictions should already be filtered by calibration/objective/learning_mode.
    Greedy and uncalibrated are auto-excluded (no target_type).
    """
    model_to_group = _model_to_group(models_by_size)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for p in predictions:
        parsed = parse_objective(p["calibration_objective"])
        if not parsed["is_calibrated"]:
            continue
        base = (p["model"], parsed["method"], parsed["loss"], p["learning_mode"])
        groups[(base, parsed["target_type"])].append(p)

    bases = {base for base, tt in groups}

    rows = []
    for base in sorted(bases, key=lambda b: tuple(x or "" for x in b)):
        if (base, "soft") not in groups or (base, "hard") not in groups:
            continue
        result = _pair_and_test(groups[(base, "soft")], groups[(base, "hard")], metric)
        if result is None:
            continue
        model, method, loss, lm = base
        obj_label = f"{method}/{loss}" if method else loss
        rows.append({"group": model_to_group.get(model, "unknown"), "model": model,
                      "objective": f"{obj_label}/{lm}", **result})

    _apply_holm(rows, alpha)

    # Pooled
    pooled = _pooled_soft_hard(groups, bases, models_by_size, metric, alpha)
    rows.extend(pooled)
    rows.sort(key=lambda r: (r["group"], r["model"] == "[pooled]", r["model"], r["objective"]))
    return rows


def compare_calibrated(
    predictions: list[dict],
    models_by_size: dict[str, list[str]],
    metric: str,
    alpha: float = 0.05,
    baseline: str | None = None,
) -> list[dict]:
    """Compare each calibrated objective vs a baseline.

    Args:
        baseline: calibration_objective to compare against (default: "uncalibrated").
            E.g. "dirichlet/ce/hard" to compare all other methods against dirichlet/CE.

    Predictions should already be filtered. Greedy is auto-excluded.
    """
    baseline = baseline or "uncalibrated"
    model_to_group = _model_to_group(models_by_size)

    index: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for p in predictions:
        index[(p["model"], p["calibration_objective"], p["learning_mode"])].append(p)

    rows = []
    model_lm_pairs = {(m, lm) for m, co, lm in index}
    for model, lm in sorted(model_lm_pairs):
        baseline_key = (model, baseline, lm)
        if baseline_key not in index:
            continue
        for m, cal_obj, l in sorted(index.keys()):
            if m != model or l != lm or cal_obj in ("greedy", baseline):
                continue
            result = _pair_and_test(index[(m, cal_obj, l)], index[baseline_key], metric)
            if result is None:
                continue
            rows.append({"group": model_to_group.get(model, "unknown"), "model": model,
                          "objective": f"{cal_obj}/{lm}", **result})

    _apply_holm(rows, alpha)

    # Pooled
    pooled = _pooled_calibrated(index, models_by_size, metric, alpha, baseline=baseline)
    rows.extend(pooled)
    rows.sort(key=lambda r: (r["group"], r["model"] == "[pooled]", r["model"], r["objective"]))
    return rows


def mixed_effects_crossed_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
    models: list[str],
    datasets: list[str],
) -> dict:
    """Mixed-effects model with crossed random effects for model and dataset.

    Fits: delta ~ 1 + (1|model) + (1|dataset), where delta = values_a - values_b.

    The paired-difference design tests whether the mean difference is significantly
    different from zero while accounting for the dependence structure when observations
    from the same model or same dataset are correlated (e.g. ablation over
    (model, dataset) pairs).

    Returns dict with mean_a, mean_b, mean_diff, coefficient, p_value, n.
    Falls back to Wilcoxon if the mixed model fails to converge.
    """
    import warnings

    import pandas as pd

    n = len(values_a)
    mean_a = float(np.mean(values_a))
    mean_b = float(np.mean(values_b))
    mean_diff = mean_a - mean_b

    delta = values_a - values_b

    df = pd.DataFrame({
        "delta": delta,
        "model": models,
        "dataset": datasets,
    })

    if delta.std() == 0:
        return {"mean_a": mean_a, "mean_b": mean_b, "mean_diff": mean_diff,
                "p_value": 1.0, "n": n, "coefficient": 0.0}

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from statsmodels.regression.mixed_linear_model import MixedLM
            import statsmodels.api as sm

            md = MixedLM.from_formula(
                "delta ~ 1",
                groups="model",
                vc_formula={"dataset": "0 + C(dataset)"},
                data=df,
            )
            result = md.fit(reml=True)
            p_value = float(result.pvalues.get("Intercept", 1.0))
            coefficient = float(result.fe_params.get("Intercept", 0.0))

            # Extract variance components
            model_var = float(result.cov_re.iloc[0, 0]) if result.cov_re.size > 0 else 0.0
            dataset_var = float(result.vcomp[0]) if len(result.vcomp) > 0 else 0.0
            residual_var = float(result.scale)
            total_var = model_var + dataset_var + residual_var

            # Robustness: OLS on deltas (no random effects)
            X = np.ones(len(delta))
            ols = sm.OLS(delta, X).fit()
            p_ols = float(ols.pvalues[0])

            # Robustness: model-only random effect on deltas
            md_model_only = MixedLM.from_formula("delta ~ 1", groups="model", data=df)
            r_model_only = md_model_only.fit(reml=True)
            p_model_only = float(r_model_only.pvalues.get("Intercept", 1.0))

    except Exception as e:
        logger.warning(f"Mixed-effects model failed ({e}), falling back to Wilcoxon")
        fallback = wilcoxon_test(values_a, values_b)
        fallback["coefficient"] = fallback["mean_diff"]
        return fallback

    if np.isnan(p_value):
        p_value = 1.0

    return {
        "mean_a": mean_a, "mean_b": mean_b, "mean_diff": mean_diff,
        "p_value": p_value, "n": n, "coefficient": coefficient,
        "var_model": model_var, "var_dataset": dataset_var, "var_residual": residual_var,
        "var_total": total_var,
        "icc_model": model_var / total_var if total_var > 0 else 0.0,
        "icc_dataset": dataset_var / total_var if total_var > 0 else 0.0,
        "p_ols": p_ols, "p_model_only": p_model_only,
    }


# Predefined ablation dimensions matching the paper's Table (Section 4.5).
# "a" = DiCE (reference), "b" = ablated variant.
ABLATION_PAIRS = {
    "ce_vs_rps": {
        "label": "Ordinal RPS loss",
        "a_objective": "dirichlet/ce/soft",
        "b_objective": "dirichlet/rps/soft",
    },
    "add_l2": {
        "label": "Add L2 reg",
        "a_objective": "dirichlet/ce/soft",
        "b_objective": "dirichlet/ce_l2/soft",
    },
    "soft_vs_hard": {
        "label": "Hard targets",
        "a_objective": "dirichlet/ce/soft",
        "b_objective": "dirichlet/ce/hard",
        "restrict_datasets": {"asap_set1", "asap_set3", "asap_set5", "csc", "paraphrase"},
    },
    "ce_vs_rps_ce": {
        "label": "RPS+CE blend",
        "a_objective": "dirichlet/ce/soft",
        "b_objective": "dirichlet/rps_ce/soft",
    },
}


def compare_ablation(
    predictions: list[dict],
    metric: str,
    dimension: str | None = None,
    method_a: str | None = None,
    method_b: str | None = None,
    learning_mode: str = "zero",
    alpha: float = 0.05,
) -> list[dict]:
    """Ablation comparison using paired-difference tests.

    For each matched pair of methods, computes paired differences and tests
    whether their mean differs from zero. When statsmodels is available, uses
    a mixed-effects model on deltas with crossed random effects for model and
    dataset; otherwise falls back to paired Wilcoxon.

    Args:
        predictions: All prediction records (multi-emotion run).
        metric: Per-item metric name (rps, mae, accuracy, etc.).
        dimension: Predefined ablation dimension ('ce_vs_rps', 'l2_vs_no_l2',
            'soft_vs_hard', or 'all'). Ignored if method_a/method_b are given.
        method_a: Custom DiCE-side calibration_objective.
        method_b: Custom variant-side calibration_objective.
        learning_mode: Filter predictions to this learning mode (default: 'zero').
        alpha: FWER for Holm-Bonferroni correction across dimensions.
    """
    # Determine which pairs to test
    if method_a and method_b:
        pairs = {"custom": {"label": f"{method_a} vs {method_b}",
                             "a_objective": method_a, "b_objective": method_b}}
    elif dimension and dimension != "all":
        if dimension not in ABLATION_PAIRS:
            raise ValueError(f"Unknown ablation dimension: {dimension}. "
                             f"Choose from: {list(ABLATION_PAIRS)}")
        pairs = {dimension: ABLATION_PAIRS[dimension]}
    else:
        pairs = ABLATION_PAIRS

    # Filter by learning mode
    if learning_mode:
        predictions = [p for p in predictions if p.get("learning_mode") == learning_mode]

    rows = []
    for dim_name, pair_info in pairs.items():
        obj_a = pair_info["a_objective"]
        obj_b = pair_info["b_objective"]
        restrict = pair_info.get("restrict_datasets")

        # Group predictions by (model, dataset/emotion, objective)
        groups_a: dict[tuple[str, str], list[dict]] = defaultdict(list)
        groups_b: dict[tuple[str, str], list[dict]] = defaultdict(list)

        for p in predictions:
            dataset = p.get("emotion", p.get("dataset", "default"))
            if restrict and dataset not in restrict:
                continue
            model = p["model"]
            cal_obj = p["calibration_objective"]
            key = (model, dataset)
            if cal_obj == obj_a:
                groups_a[key].append(p)
            elif cal_obj == obj_b:
                groups_b[key].append(p)

        common_keys = sorted(set(groups_a) & set(groups_b))
        if len(common_keys) < 3:
            logger.warning(f"Ablation {dim_name}: only {len(common_keys)} "
                           f"(model, dataset) pairs — skipping")
            continue

        values_a, values_b = [], []
        models, datasets = [], []

        if metric in AGGREGATE_METRICS:
            # Aggregate metrics (kappa, ece): one value per (model, dataset) group
            for model, dataset in common_keys:
                preds_a = groups_a[(model, dataset)]
                preds_b = groups_b[(model, dataset)]
                values_a.append(compute_group_metric(preds_a, metric))
                values_b.append(compute_group_metric(preds_b, metric))
                models.append(model)
                datasets.append(dataset)
        else:
            # Per-item metrics: pair items by item_id for maximum power
            for model, dataset in common_keys:
                by_id_a = {_item_key(p): p for p in groups_a[(model, dataset)]}
                by_id_b = {_item_key(p): p for p in groups_b[(model, dataset)]}
                common_items = sorted(set(by_id_a) & set(by_id_b))
                for item_id in common_items:
                    values_a.append(compute_item_metric(by_id_a[item_id], metric))
                    values_b.append(compute_item_metric(by_id_b[item_id], metric))
                    models.append(model)
                    datasets.append(dataset)

        if len(values_a) < 3:
            logger.warning(f"Ablation {dim_name}: only {len(values_a)} "
                           f"observations — skipping")
            continue

        result = mixed_effects_crossed_test(
            np.array(values_a), np.array(values_b), models, datasets,
        )

        rows.append({
            "dimension": dim_name,
            "label": pair_info["label"],
            "objective_a": obj_a,
            "objective_b": obj_b,
            "metric": metric,
            **result,
        })

    _apply_holm(rows, alpha)
    return rows


def format_ablation_table(results: list[dict], title: str) -> str:
    """Format ablation comparison results as an aligned text table."""
    lines = [f"\n=== {title} ==="]
    if not results:
        lines.append("No results to display.")
        return "\n".join(lines)

    headers = ["Dimension", "Label", "Mean(A)", "Mean(B)", "Diff",
               "Coeff", "p-adj", "N", "Sig"]
    col_widths = [max(len(h), 8) for h in headers]

    for r in results:
        vals = [
            r["dimension"], r["label"],
            f"{r['mean_a']:.3f}", f"{r['mean_b']:.3f}", f"{r['mean_diff']:+.3f}",
            f"{r.get('coefficient', 0.0):+.4f}",
            f"{r.get('p_adjusted', r['p_value']):.4f}", str(r["n"]),
            r.get("sig", ""),
        ]
        for i, v in enumerate(vals):
            col_widths[i] = max(col_widths[i], len(v))

    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    lines.append(fmt.format(*headers))
    lines.append("─" * sum(col_widths + [2 * (len(col_widths) - 1)]))

    for r in results:
        vals = [
            r["dimension"], r["label"],
            f"{r['mean_a']:.3f}", f"{r['mean_b']:.3f}", f"{r['mean_diff']:+.3f}",
            f"{r.get('coefficient', 0.0):+.4f}",
            f"{r.get('p_adjusted', r['p_value']):.4f}", str(r["n"]),
            r.get("sig", ""),
        ]
        lines.append(fmt.format(*vals))

    return "\n".join(lines)


def _compare_groups_mixed_model(
    preds: list[dict],
    group_a_models: set[str],
    group_b_models: set[str],
    metric: str,
) -> dict | None:
    """Linear mixed-effects model: metric ~ size_group + (1|model) + (1|dataset).

    Treats model and dataset as crossed random effects, size_group as fixed effect.
    For aggregate metrics (kappa, ece, etc.), one value per (model, dataset) group is
    computed before building the dataframe.
    """
    import warnings
    import pandas as pd

    rows_data = []
    if metric in AGGREGATE_METRICS:
        # Group predictions by (model, dataset) and compute aggregate per group
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for p in preds:
            model = p["model"]
            if model not in group_a_models and model not in group_b_models:
                continue
            groups[(model, p.get("emotion", "unknown"))].append(p)
        for (model, dataset), group_preds in groups.items():
            val = compute_group_metric(group_preds, metric)
            size_group = "small" if model in group_a_models else "large"
            rows_data.append({
                "value": val, "is_large": 1.0 if size_group == "large" else 0.0,
                "model": model, "dataset": dataset,
            })
    else:
        for p in preds:
            model = p["model"]
            if model not in group_a_models and model not in group_b_models:
                continue
            val = compute_item_metric(p, metric)
            size_group = "small" if model in group_a_models else "large"
            rows_data.append({
                "value": val, "is_large": 1.0 if size_group == "large" else 0.0,
                "model": model, "dataset": p.get("emotion", "unknown"),
            })

    if len(rows_data) < 10:
        return None

    df = pd.DataFrame(rows_data)

    # Check for zero variance (all identical predictions)
    if df["value"].std() == 0:
        mean_val = float(df["value"].mean())
        return {"mean_a": mean_val, "mean_b": mean_val, "mean_diff": 0.0,
                "p_value": 1.0, "n": len(df), "sig": ""}

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from statsmodels.regression.mixed_linear_model import MixedLM
            md = MixedLM.from_formula(
                "value ~ is_large", groups="model",
                vc_formula={"dataset": "0 + C(dataset)"},
                data=df,
            )
            result = md.fit(reml=True)
            p_value = result.pvalues.get("is_large", 1.0)
    except Exception:
        return None

    mean_a = float(df[df["is_large"] == 0]["value"].mean())
    mean_b = float(df[df["is_large"] == 1]["value"].mean())
    p_value = float(p_value)
    if np.isnan(p_value):
        p_value = 1.0

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_a - mean_b,
        "p_value": p_value,
        "n": len(df),
        "sig": _sig_marker(p_value),
    }


def compare_small_large(
    predictions: list[dict],
    models_by_size: dict[str, list[str]],
    metric: str,
    alpha: float = 0.05,
) -> list[dict]:
    """Compare small vs large model groups using linear mixed-effects model.

    Uses metric ~ size_group + (1|model) to account for model-level variance.
    Falls back to per-item averaging with Wilcoxon if mixed model fails.
    """
    small_models = set(models_by_size.get("small", []))
    large_models = set(models_by_size.get("large", []))

    # Group by (calibration_objective, learning_mode) for per-config comparisons
    config_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in predictions:
        if p["model"] in small_models or p["model"] in large_models:
            config_groups[(p["calibration_objective"], p["learning_mode"])].append(p)

    rows = []
    for cal_obj, lm in sorted(config_groups):
        preds = config_groups[(cal_obj, lm)]
        result = _compare_groups_mixed_model(preds, small_models, large_models, metric)
        if result is None:
            # Fall back to item-averaging Wilcoxon
            result = _compare_groups_by_item_avg(preds, small_models, large_models, metric)
        if result is None:
            continue
        rows.append({"group": "small-vs-large", "model": "[mixed]",
                      "objective": f"{cal_obj}/{lm}", **result})

    _apply_holm(rows, alpha)

    # Overall pooled across all configs
    all_preds = [p for p in predictions if p["model"] in small_models or p["model"] in large_models]
    if all_preds:
        overall = _compare_groups_mixed_model(all_preds, small_models, large_models, metric)
        if overall is None:
            overall = _compare_groups_by_item_avg(all_preds, small_models, large_models, metric)
        if overall is not None:
            overall["p_adjusted"] = overall["p_value"]
            overall["sig"] = _sig_marker(overall["p_value"])
            rows.append({"group": "small-vs-large", "model": "[mixed]",
                          "objective": "[all]", **overall})

    rows.sort(key=lambda r: (r["objective"] == "[all]", r["objective"]))
    return rows


def _compare_groups_by_item_avg(
    preds: list[dict],
    group_a_models: set[str],
    group_b_models: set[str],
    metric: str,
) -> dict | None:
    """For each item, average metric across group_a models and group_b models, then Wilcoxon."""
    if metric in AGGREGATE_METRICS:
        return None  # aggregate metrics cannot be averaged per-item
    # Collect per-item per-model metrics
    item_metrics_a: dict[tuple, list[float]] = defaultdict(list)
    item_metrics_b: dict[tuple, list[float]] = defaultdict(list)
    for p in preds:
        key = _item_key(p)
        val = compute_item_metric(p, metric)
        if p["model"] in group_a_models:
            item_metrics_a[key].append(val)
        elif p["model"] in group_b_models:
            item_metrics_b[key].append(val)

    # Average per item, only for items present in both groups
    common_items = sorted(set(item_metrics_a) & set(item_metrics_b))
    if len(common_items) < 3:
        return None
    avg_a = np.array([np.mean(item_metrics_a[k]) for k in common_items])
    avg_b = np.array([np.mean(item_metrics_b[k]) for k in common_items])
    return wilcoxon_test(avg_a, avg_b)


# ---------------------------------------------------------------------------
# Pooling helpers (shared across comparisons)
# ---------------------------------------------------------------------------

def _model_to_group(models_by_size: dict[str, list[str]]) -> dict[str, str]:
    """Build model -> size group lookup."""
    result = {}
    for group, models in models_by_size.items():
        for m in models:
            result[m] = group
    return result


def _pooled_two_conditions(
    index: dict,
    models_by_size: dict[str, list[str]],
    metric: str,
    alpha: float,
    condition_key: str,
    val_a: str,
    val_b: str,
) -> list[dict]:
    """Pooled Wilcoxon for two conditions across models in each size group."""
    pooled_rows = []
    for group, models in models_by_size.items():
        if metric in AGGREGATE_METRICS:
            # Collect all paired predictions grouped by (model, emotion)
            agg_a: dict[tuple, list[dict]] = defaultdict(list)
            agg_b: dict[tuple, list[dict]] = defaultdict(list)
            for model in models:
                model_objs = {co for m, co, lm in index if m == model}
                for cal_obj in model_objs:
                    key_a = (model, cal_obj, val_a)
                    key_b = (model, cal_obj, val_b)
                    if key_a not in index or key_b not in index:
                        continue
                    for p in index[key_a]:
                        agg_a[(model, p.get("emotion", ""))].append(p)
                    for p in index[key_b]:
                        agg_b[(model, p.get("emotion", ""))].append(p)
            common_keys = sorted(set(agg_a) & set(agg_b))
            if len(common_keys) >= 3:
                vals_a = np.array([compute_group_metric(agg_a[k], metric) for k in common_keys])
                vals_b = np.array([compute_group_metric(agg_b[k], metric) for k in common_keys])
                result = wilcoxon_test(vals_a, vals_b)
                pooled_rows.append({"group": group, "model": "[pooled]", "objective": "[all]", **result})
        else:
            obj_diffs: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
            all_a: list[float] = []
            all_b: list[float] = []

            for model in models:
                model_objs = {co for m, co, lm in index if m == model}
                for cal_obj in model_objs:
                    key_a = (model, cal_obj, val_a)
                    key_b = (model, cal_obj, val_b)
                    if key_a not in index or key_b not in index:
                        continue
                    by_id_a = {_item_key(p): p for p in index[key_a]}
                    by_id_b = {_item_key(p): p for p in index[key_b]}
                    for i in sorted(set(by_id_a) & set(by_id_b)):
                        va = compute_item_metric(by_id_a[i], metric)
                        vb = compute_item_metric(by_id_b[i], metric)
                        obj_diffs[cal_obj][0].append(va)
                        obj_diffs[cal_obj][1].append(vb)
                        all_a.append(va)
                        all_b.append(vb)

            for cal_obj in sorted(obj_diffs):
                va, vb = obj_diffs[cal_obj]
                if len(va) >= 3:
                    result = wilcoxon_test(np.array(va), np.array(vb))
                    pooled_rows.append({"group": group, "model": "[pooled]", "objective": cal_obj, **result})

            if len(all_a) >= 3:
                result = wilcoxon_test(np.array(all_a), np.array(all_b))
                pooled_rows.append({"group": group, "model": "[pooled]", "objective": "[all]", **result})

    _apply_holm(pooled_rows, alpha)
    return pooled_rows


def _pooled_soft_hard(groups, bases, models_by_size, metric, alpha):
    """Pooled Wilcoxon for soft vs hard across models in each size group."""
    pooled_rows = []
    for group_name, models in models_by_size.items():
        if metric in AGGREGATE_METRICS:
            agg_a: dict[tuple, list[dict]] = defaultdict(list)
            agg_b: dict[tuple, list[dict]] = defaultdict(list)
            for base in sorted(bases):
                if base[0] not in models:
                    continue
                if (base, "soft") not in groups or (base, "hard") not in groups:
                    continue
                model = base[0]
                for p in groups[(base, "soft")]:
                    agg_a[(model, p.get("emotion", ""))].append(p)
                for p in groups[(base, "hard")]:
                    agg_b[(model, p.get("emotion", ""))].append(p)
            common_keys = sorted(set(agg_a) & set(agg_b))
            if len(common_keys) >= 3:
                vals_a = np.array([compute_group_metric(agg_a[k], metric) for k in common_keys])
                vals_b = np.array([compute_group_metric(agg_b[k], metric) for k in common_keys])
                result = wilcoxon_test(vals_a, vals_b)
                pooled_rows.append({"group": group_name, "model": "[pooled]", "objective": "[all]", **result})
        else:
            all_a, all_b = [], []
            for base in sorted(bases):
                if base[0] not in models:
                    continue
                if (base, "soft") not in groups or (base, "hard") not in groups:
                    continue
                by_id_a = {_item_key(p): p for p in groups[(base, "soft")]}
                by_id_b = {_item_key(p): p for p in groups[(base, "hard")]}
                for i in sorted(set(by_id_a) & set(by_id_b)):
                    all_a.append(compute_item_metric(by_id_a[i], metric))
                    all_b.append(compute_item_metric(by_id_b[i], metric))

            if len(all_a) >= 3:
                result = wilcoxon_test(np.array(all_a), np.array(all_b))
                pooled_rows.append({"group": group_name, "model": "[pooled]", "objective": "[all]", **result})

    _apply_holm(pooled_rows, alpha)
    return pooled_rows


def _pooled_calibrated(index, models_by_size, metric, alpha, baseline="uncalibrated"):
    """Pooled Wilcoxon for calibrated vs baseline across models in each size group."""
    pooled_rows = []
    for group_name, models in models_by_size.items():
        if metric in AGGREGATE_METRICS:
            agg_a: dict[tuple, list[dict]] = defaultdict(list)
            agg_b: dict[tuple, list[dict]] = defaultdict(list)
            for model in models:
                for (m, cal_obj, lm) in sorted(index.keys()):
                    if m != model or cal_obj in ("greedy", baseline):
                        continue
                    baseline_key = (model, baseline, lm)
                    if baseline_key not in index:
                        continue
                    for p in index[(m, cal_obj, lm)]:
                        agg_a[(model, p.get("emotion", ""))].append(p)
                    for p in index[baseline_key]:
                        agg_b[(model, p.get("emotion", ""))].append(p)
            common_keys = sorted(set(agg_a) & set(agg_b))
            if len(common_keys) >= 3:
                vals_a = np.array([compute_group_metric(agg_a[k], metric) for k in common_keys])
                vals_b = np.array([compute_group_metric(agg_b[k], metric) for k in common_keys])
                result = wilcoxon_test(vals_a, vals_b)
                pooled_rows.append({"group": group_name, "model": "[pooled]", "objective": "[all]", **result})
        else:
            all_a, all_b = [], []
            for model in models:
                for (m, cal_obj, lm) in sorted(index.keys()):
                    if m != model or cal_obj in ("greedy", baseline):
                        continue
                    baseline_key = (model, baseline, lm)
                    if baseline_key not in index:
                        continue
                    by_id_a = {_item_key(p): p for p in index[(m, cal_obj, lm)]}
                    by_id_b = {_item_key(p): p for p in index[baseline_key]}
                    for i in sorted(set(by_id_a) & set(by_id_b)):
                        all_a.append(compute_item_metric(by_id_a[i], metric))
                        all_b.append(compute_item_metric(by_id_b[i], metric))

            if len(all_a) >= 3:
                result = wilcoxon_test(np.array(all_a), np.array(all_b))
                pooled_rows.append({"group": group_name, "model": "[pooled]", "objective": "[all]", **result})

    _apply_holm(pooled_rows, alpha)
    return pooled_rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def format_comparison_table(results: list[dict], title: str) -> str:
    """Format comparison results as an aligned text table."""
    lines = [f"\n=== {title} ==="]
    if not results:
        lines.append("No results to display.")
        return "\n".join(lines)

    headers = ["Group", "Model", "Objective", "Mean(A)", "Mean(B)", "Diff", "p-adj", "N", "Sig"]
    col_widths = [max(len(h), 10) for h in headers]

    for r in results:
        vals = [
            r["group"], r["model"], r["objective"],
            f"{r['mean_a']:.3f}", f"{r['mean_b']:.3f}", f"{r['mean_diff']:+.3f}",
            f"{r.get('p_adjusted', r['p_value']):.4f}", str(r["n"]),
            r.get("sig", ""),
        ]
        for i, v in enumerate(vals):
            col_widths[i] = max(col_widths[i], len(v))

    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    lines.append(fmt.format(*headers))
    lines.append("─" * sum(col_widths + [2 * (len(col_widths) - 1)]))

    prev_group = None
    for r in results:
        group = r["group"]
        if prev_group is not None and group != prev_group:
            lines.append("─" * sum(col_widths + [2 * (len(col_widths) - 1)]))
        prev_group = group
        vals = [
            group, r["model"], r["objective"],
            f"{r['mean_a']:.3f}", f"{r['mean_b']:.3f}", f"{r['mean_diff']:+.3f}",
            f"{r.get('p_adjusted', r['p_value']):.4f}", str(r["n"]),
            r.get("sig", ""),
        ]
        lines.append(fmt.format(*vals))

    # Append variance components if available (from mixed-effects models)
    for r in results:
        if "var_model" in r:
            lines.append("")
            lines.append(f"  Variance components: model={r['var_model']:.4f}, dataset={r['var_dataset']:.4f}, residual={r['var_residual']:.4f}")
            lines.append(f"  ICC: model={r['icc_model']:.3f}, dataset={r['icc_dataset']:.3f}")
            lines.append(f"  Robustness: p(OLS)={r['p_ols']:.4f}, p(model-only RE)={r['p_model_only']:.4f}")
            break  # Only print once

    return "\n".join(lines)


def save_comparison_csv(results: list[dict], path: Path) -> None:
    """Save comparison results as CSV."""
    if not results:
        return
    columns = ["group", "model", "objective", "mean_a", "mean_b", "mean_diff",
               "median_diff", "statistic", "p_value", "p_adjusted", "sig", "n",
               "var_model", "var_dataset", "var_residual", "icc_model", "icc_dataset",
               "p_ols", "p_model_only"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

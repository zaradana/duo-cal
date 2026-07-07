"""CLI handler for DUO-Cal hyperparameter sensitivity analysis (t, λ)."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.core.logger import get_logger
from src.evaluation.agreement import weighted_cohen_kappa
from src.evaluation.decoding import decode_median
from src.evaluation.losses import is_unimodal, ranked_probability_score
from src.evaluation.metrics import ece

logger = get_logger(__name__)

T_VALUES = [0.5, 1.0, 2.0, 3.0]
LAMBDA_VALUES = [0.01, 0.05, 0.1, 0.5, 1.0]
SIGMA_VALUES = [1.0]  # default: no sigma sweep unless requested


def label_logprobs_to_logits(label_logprobs: dict, label_min: int, label_k: int, missing_logit: float = -100.0) -> list[float]:
    """Convert {label: logprob} dict to K-length logit array."""
    logits = [missing_logit] * label_k
    for label_str, lp in label_logprobs.items():
        try:
            idx = int(label_str) - label_min
            if 0 <= idx < label_k:
                logits[idx] = lp
        except (ValueError, IndexError):
            pass
    return logits


def load_run_data(run_dir: Path) -> dict | None:
    """Load items, logprobs, and targets from a completed run directory."""
    parts = run_dir.name.split("_", 2)
    dataset = parts[2] if len(parts) > 2 else run_dir.name

    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        return None

    config_path = run_dir / "config_snapshot.yaml"
    import yaml
    with open(config_path) as f:
        yaml.safe_load(f)

    datasets_path = run_dir / "datasets.yaml"
    with open(datasets_path) as f:
        ds_config = yaml.safe_load(f)

    ds_info = None
    for name, info in ds_config.get("datasets", ds_config).items():
        if name == dataset or (isinstance(info, dict) and not info.get("internal", False)):
            ds_info = info
            break

    if ds_info is None:
        first_val = list(ds_config.values())[0]
        ds_info = first_val if isinstance(first_val, dict) else {"label_min": 1, "label_max": 10}

    label_min = ds_info.get("label_min", 1)
    label_max = ds_info.get("label_max", 10)
    K = label_max - label_min + 1

    cal_dir = run_dir / "calibration"
    if not cal_dir.exists():
        return None

    return {"dataset": dataset, "label_min": label_min, "K": K, "run_dir": run_dir}


def run_sensitivity_for_dataset(config, dataset: str, t: float, lam: float, sigma: float = 1.0) -> list[dict]:
    """Re-fit DUO-Cal with given (t, λ) on one dataset.

    Uses the cached inference results; the val/test split is derived
    deterministically from the config's split_ratio and seed.
    """
    from src.data.dataset import DatasetLoader
    from src.pipeline.pipeline import build_distributions, calibrate_distributions
    from src.data.cache import InferenceCache
    from src.cli.sampling_robustness import _find_prompt_version_in_cache

    # Clone config so we don't mutate the caller's copy
    config = config.model_copy(deep=True)
    config.calibration.methods = ["dirichlet"]
    config.calibration.objectives = ["sce_orcu"]
    config.calibration.target_types = ["hard"]
    config.calibration.unimodal_t = t
    config.calibration.unimodal_lambda = lam
    config.calibration.sord_sigma = sigma

    loader = DatasetLoader(
        emotions_config=Path(config.dataset.emotions_config),
        split_ratio=config.dataset.split_ratio,
        seed=config.dataset.seed,
    )
    items = loader.load_emotion(dataset)
    if not items:
        return []

    K = items[0].label_k
    label_min = items[0].label_min

    cache = InferenceCache()

    rows = []
    for model_config in config.models:
        prompt_version = _find_prompt_version_in_cache(
            cache.cache_dir, model_config.name, dataset,
        )
        if prompt_version is None:
            continue

        matched_items = []
        matched_results = []
        for item in items:
            cached = cache.get(model_config.name, dataset, prompt_version, item.item_id)
            if cached is not None:
                matched_items.append(item)
                matched_results.append(cached)

        if not matched_results:
            continue

        item_dists = build_distributions(matched_items, matched_results)

        cal_results, _ = calibrate_distributions(
            matched_items, matched_results, item_dists, config.calibration,
        )

        cal_key = None
        for k in cal_results:
            if "sce_orcu" in k and "hard" in k:
                cal_key = k
                break
        if cal_key is None:
            continue

        cal_dists, _, _calibrator = cal_results[cal_key]

        test_indices = [i for i, it in enumerate(matched_items) if it.split == "test"]
        if not test_indices:
            continue

        test_dists = [np.array(cal_dists[i]) for i in test_indices]
        test_targets = [matched_items[i].hard_expert_target() for i in test_indices]

        ece_val = ece(test_dists, test_targets, label_min=label_min)

        uni_val = sum(1.0 for d in test_dists if is_unimodal(d)) / len(test_dists)

        rps_vals = []
        for d, tgt in zip(test_dists, test_targets):
            q = np.zeros(K)
            q[tgt - label_min] = 1.0
            rps_vals.append(ranked_probability_score(d, q))
        rps_val = float(np.mean(rps_vals))

        preds = [decode_median(d.tolist(), label_min=label_min) for d in test_dists]
        mae_val = float(np.mean([abs(p - tgt) for p, tgt in zip(preds, test_targets)]))

        kappa_val = weighted_cohen_kappa(
            preds, test_targets,
            label_min=label_min, label_max=label_min + K - 1,
        )

        rows.append({
            "t": t,
            "lambda": lam,
            "sigma": sigma,
            "dataset": dataset,
            "model": model_config.name,
            "ece": round(ece_val, 4),
            "unimodality": round(uni_val, 4),
            "rps": round(rps_val, 4),
            "mae": round(mae_val, 4),
            "kappa": round(kappa_val, 4),
        })

    return rows


def cmd_sensitivity(args):
    """Run DUO-Cal (t, λ, σ) sensitivity analysis.

    Uses cached inference results directly; val/test splits come from the
    config's split_ratio and seed (deterministic). No output run directories
    are needed.
    """
    from src.data.schemas import ExperimentConfig

    config = ExperimentConfig.from_yaml(Path(args.config))
    datasets = args.datasets
    t_vals = args.t_values
    lam_vals = args.lambda_values
    sigma_vals = args.sigma_values

    logger.info(
        f"Sensitivity config: split_ratio={config.dataset.split_ratio}, "
        f"seed={config.dataset.seed}"
    )
    total = len(t_vals) * len(lam_vals) * len(sigma_vals) * len(datasets)
    logger.info(f"Sensitivity: {len(t_vals)} t × {len(lam_vals)} λ × {len(sigma_vals)} σ × {len(datasets)} datasets = {total} runs")

    all_rows = []
    done = 0

    for t in t_vals:
        for lam in lam_vals:
            for sigma in sigma_vals:
                for ds_name in datasets:
                    done += 1
                    logger.info(f"[{done}/{total}] t={t}, λ={lam}, σ={sigma}, dataset={ds_name}")
                    try:
                        rows = run_sensitivity_for_dataset(config, ds_name, t, lam, sigma=sigma)
                        all_rows.extend(rows)
                    except Exception as e:
                        logger.error(f"  FAILED: {e}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)
        logger.info(f"Saved {len(all_rows)} rows to {output_path}")

    _print_summary(all_rows)


def _print_summary(all_rows: list[dict]):
    """Print sensitivity summary table."""
    if not all_rows:
        logger.info("No results to summarize.")
        return

    logger.info("")
    logger.info("=" * 80)
    logger.info("SENSITIVITY SUMMARY — mean ± std across models × datasets")
    logger.info("=" * 80)
    logger.info(f"{'t':>5s} {'λ':>6s} {'σ':>6s} {'ECE':>12s} {'Unimodality':>14s} {'RPS':>12s} {'MAE':>12s} {'κ':>12s}")
    logger.info("-" * 90)

    grouped = defaultdict(list)
    for r in all_rows:
        grouped[(r["t"], r["lambda"], r.get("sigma", 1.0))].append(r)

    for (t, lam, sigma) in sorted(grouped.keys()):
        rr = grouped[(t, lam, sigma)]
        def fmt(key, rr=rr):
            vals = [r[key] for r in rr]
            return f"{np.mean(vals):.3f}±{np.std(vals):.3f}"
        logger.info(f"{t:5.1f} {lam:6.2f} {sigma:6.2f} {fmt('ece'):>12s} {fmt('unimodality'):>14s} {fmt('rps'):>12s} {fmt('mae'):>12s} {fmt('kappa'):>12s}")

    logger.info(f"\n({len(all_rows)} total observations: {len(grouped)} (t,λ,σ) tuples × ~{len(all_rows)//max(len(grouped),1)} model-datasets)")

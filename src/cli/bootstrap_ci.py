"""CLI handler for bootstrap confidence intervals on per-model metrics.

Computes 95% CIs for a set of metrics by bootstrapping the test set.
Designed to be run post-hoc on a completed run directory, without modifying
the standard pipeline.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.core.logger import get_logger

logger = get_logger(__name__)


def _compute_metric(metric: str, dists: np.ndarray, hard_targets: list[int], label_min: int) -> float:
    """Compute a single metric on a set of items."""
    from src.evaluation.losses import ranked_probability_score, is_unimodal
    from src.evaluation.metrics import ece as compute_ece
    from src.evaluation.agreement import weighted_cohen_kappa
    from src.evaluation.decoding import decode_median

    K = len(dists[0])
    n = len(dists)

    if metric == "rps":
        vals = []
        for d, t in zip(dists, hard_targets):
            q = np.zeros(K)
            q[t - label_min] = 1.0
            vals.append(ranked_probability_score(d, q))
        return float(np.mean(vals))

    if metric == "mae":
        preds = [decode_median(d.tolist(), label_min=label_min) for d in dists]
        return float(np.mean([abs(p - t) for p, t in zip(preds, hard_targets)]))

    if metric == "within_1":
        preds = [decode_median(d.tolist(), label_min=label_min) for d in dists]
        return float(np.mean([1.0 if abs(p - t) <= 1 else 0.0 for p, t in zip(preds, hard_targets)]))

    if metric == "accuracy":
        preds = [decode_median(d.tolist(), label_min=label_min) for d in dists]
        return float(np.mean([1.0 if p == t else 0.0 for p, t in zip(preds, hard_targets)]))

    if metric == "unimodality":
        return float(np.mean([1.0 if is_unimodal(d) else 0.0 for d in dists]))

    if metric == "ece":
        return float(compute_ece([dists[i] for i in range(n)], list(hard_targets), label_min=label_min))

    if metric == "kappa":
        preds = [decode_median(d.tolist(), label_min=label_min) for d in dists]
        return float(weighted_cohen_kappa(
            preds, list(hard_targets),
            label_min=label_min, label_max=label_min + K - 1,
        ))

    raise ValueError(f"Unknown metric: {metric}")


def _bootstrap_ci(
    dists: np.ndarray,
    hard_targets: list[int],
    label_min: int,
    metric: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float]:
    """Return (point estimate, ci_low, ci_high) for a metric via bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(dists)
    hard_targets_arr = np.array(hard_targets)

    point = _compute_metric(metric, dists, list(hard_targets_arr), label_min)

    boot_vals = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_dists = dists[idx]
        boot_hard = list(hard_targets_arr[idx])
        try:
            val = _compute_metric(metric, boot_dists, boot_hard, label_min)
            boot_vals.append(val)
        except Exception:
            continue

    if not boot_vals:
        return point, float("nan"), float("nan")

    ci_low = float(np.percentile(boot_vals, 2.5))
    ci_high = float(np.percentile(boot_vals, 97.5))
    return point, ci_low, ci_high


def cmd_bootstrap_ci(args):
    """Compute bootstrap 95% CIs for metrics on test items from a run directory.

    Loads predictions.jsonl, filters to test split, and bootstraps per
    (model, objective, metric). Writes a CSV with point estimates and 95% CIs.
    """
    run_dir = Path(args.run_dir)
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        logger.error(f"predictions.jsonl not found in {run_dir}")
        return

    # Group predictions by (model, objective)
    # Each prediction has item_id, model, split, pred_distribution, expert_hard_target,
    #                     calibration_objective, learning_mode
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with open(pred_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") != "test":
                continue
            obj = rec.get("calibration_objective", "")
            mode = rec.get("learning_mode", "zero")
            # Normalize objective to include learning mode suffix (matches metrics.json keys)
            full_obj = f"{obj}/{mode}"
            if full_obj not in args.objectives:
                continue
            if not rec.get("pred_distribution"):
                continue
            groups[(rec["model"], full_obj)].append(rec)

    if not groups:
        logger.error(f"No matching predictions found for objectives {args.objectives}")
        return

    # Infer label_min from the minimum expert_hard_target across all matched predictions
    all_targets = [int(p["expert_hard_target"]) for group in groups.values() for p in group]
    label_min = min(all_targets)

    logger.info(
        f"Bootstrap CI: run={run_dir.name}, "
        f"n_bootstrap={args.n_bootstrap}, "
        f"objectives={len(args.objectives)}, metrics={args.metrics}"
    )

    rows: list[dict] = []
    for (model, obj), preds in sorted(groups.items()):
        dists = np.array([p["pred_distribution"] for p in preds])
        hard_targets = [int(p["expert_hard_target"]) for p in preds]
        n = len(dists)
        logger.info(f"  {model} / {obj}: n={n}")
        for metric in args.metrics:
            point, lo, hi = _bootstrap_ci(
                dists, hard_targets, label_min,
                metric, args.n_bootstrap, args.seed,
            )
            rows.append({
                "model": model, "objective": obj, "metric": metric,
                "n": n, "point": point, "ci_low": lo, "ci_high": hi,
                "ci_halfwidth": (hi - lo) / 2,
            })
            logger.info(
                f"    {metric:12s}: {point:.4f} [{lo:.4f}, {hi:.4f}] (±{(hi-lo)/2:.4f})"
            )

    # Write CSV
    out_path = Path(args.output) if args.output else run_dir / "bootstrap_ci.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "objective", "metric", "n",
                           "point", "ci_low", "ci_high", "ci_halfwidth"],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Saved {len(rows)} rows to {out_path}")

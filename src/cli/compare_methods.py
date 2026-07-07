"""CLI handler for cross-dataset method comparison."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from src.core.logger import get_logger

logger = get_logger(__name__)

NON_PARAMETRIC = {"histogram_binning", "isotonic_regression"}
OBJ_NAMES = {"rps", "wasserstein_1", "soft_nll", "ce", "rps_l2", "rps_ce"}


def _normalize_key(key: str) -> str:
    parts = key.split("/")
    if parts[0] in NON_PARAMETRIC and len(parts) >= 3 and parts[1] in OBJ_NAMES:
        return "/".join([parts[0]] + parts[2:])
    return key


def _find_method_key(data: dict, target: str) -> str | None:
    """Find a method key in data, handling /zero suffix and normalization."""
    # Try exact match
    if target in data:
        return target
    # Try with /zero suffix
    if f"{target}/zero" in data:
        return f"{target}/zero"
    # Try normalized versions of all keys
    for key in data:
        if _normalize_key(key) == target or _normalize_key(key) == f"{target}/zero":
            return key
        if key.rstrip("/zero") == target or key == f"{target}/zero":
            return key
    return None


def cmd_compare_methods(args):
    """Compare two calibration methods across multiple run directories."""
    method_a = args.method_a
    method_b = args.method_b
    run_dirs = [Path(rd) for rd in args.run_dirs]
    metric_filter = getattr(args, "metric", "all")

    logger.info(f"Comparing {method_a} vs {method_b} across {len(run_dirs)} runs")

    # --- Collect performance/distribution/confidence metrics from metrics.json ---
    perf_pairs: dict[str, list[tuple[float, float]]] = {}  # metric -> [(val_a, val_b), ...]

    for run_dir in run_dirs:
        mpath = run_dir / "metrics.json"
        if not mpath.exists():
            logger.warning(f"No metrics.json in {run_dir}")
            continue

        dataset = run_dir.name.split("_", 3)[-1] if "_" in run_dir.name else run_dir.name

        with open(mpath) as f:
            data = json.load(f)

        for model, methods in data.items():
            if not isinstance(methods, dict):
                continue

            key_a = _find_method_key(methods, method_a)
            key_b = _find_method_key(methods, method_b)

            if key_a is None or key_b is None:
                continue

            metrics_a = methods[key_a]
            metrics_b = methods[key_b]

            if not isinstance(metrics_a, dict) or not isinstance(metrics_b, dict):
                continue

            # Collect all numeric metrics present in both
            for metric_name in metrics_a:
                if metric_name.endswith("_ci") or metric_name == "tau":
                    continue
                val_a = metrics_a.get(metric_name)
                val_b = metrics_b.get(metric_name)
                if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
                    perf_pairs.setdefault(metric_name, []).append((val_a, val_b))

    # --- Collect agreement metrics from agreement.json ---
    agreement_pairs: dict[str, list[tuple[float, float]]] = {}

    for run_dir in run_dirs:
        apath = run_dir / "agreement.json"
        if not apath.exists():
            continue

        with open(apath) as f:
            adata = json.load(f)

        key_a = _find_method_key(adata, method_a)
        key_b = _find_method_key(adata, method_b)

        if key_a is None or key_b is None:
            continue

        em_a = adata[key_a].get("expert_model", {})
        em_b = adata[key_b].get("expert_model", {})

        for model in em_a:
            if model not in em_b:
                continue
            vals_a = em_a[model]
            vals_b = em_b[model]

            for metric_name in ["mean_kappa", "kappa", "mean_spearman", "spearman_rho"]:
                va = vals_a.get(metric_name)
                vb = vals_b.get(metric_name)
                if va is not None and vb is not None:
                    # Normalize name
                    clean_name = metric_name.replace("mean_", "")
                    if clean_name == "spearman_rho":
                        clean_name = "spearman"
                    agreement_pairs.setdefault(clean_name, []).append((va, vb))

    # --- Run Wilcoxon tests ---
    all_metrics = {}
    all_metrics.update(perf_pairs)
    all_metrics.update(agreement_pairs)

    # Filter to requested metric
    if metric_filter != "all":
        all_metrics = {k: v for k, v in all_metrics.items() if k == metric_filter}

    if not all_metrics:
        logger.error("No paired observations found. Check method keys and run directories.")
        return

    results = []
    for metric_name in sorted(all_metrics):
        pairs = all_metrics[metric_name]
        vals_a = np.array([p[0] for p in pairs])
        vals_b = np.array([p[1] for p in pairs])
        diff = vals_a - vals_b
        n = len(diff)

        mean_a = float(np.mean(vals_a))
        mean_b = float(np.mean(vals_b))
        mean_diff = float(np.mean(diff))

        if np.all(diff == 0) or n < 3:
            p_value = 1.0
            statistic = 0.0
        else:
            statistic, p_value = scipy_stats.wilcoxon(vals_a, vals_b)
            statistic = float(statistic)
            p_value = float(p_value)

        sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""

        # Determine which is better (lower is better for losses, higher for agreement/accuracy)
        higher_better = metric_name in {"accuracy", "within_1", "kappa", "spearman", "alpha", "top_prob", "within_1_prob"}
        if higher_better:
            winner = "A" if mean_a > mean_b else "B" if mean_b > mean_a else "="
        else:
            winner = "A" if mean_a < mean_b else "B" if mean_b < mean_a else "="

        results.append({
            "metric": metric_name,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": mean_diff,
            "n_pairs": n,
            "statistic": statistic,
            "p_value": p_value,
            "sig": sig,
            "winner": winner,
        })

    # --- Print table ---
    logger.info(f"\n=== {method_a} (A) vs {method_b} (B) ===")
    logger.info(f"{'Metric':<20} {'Mean(A)':>8} {'Mean(B)':>8} {'Diff':>8} {'N':>5} {'p-value':>8} {'Sig':>4} {'Winner':>7}")
    logger.info("-" * 80)
    for r in results:
        logger.info(
            f"{r['metric']:<20} {r['mean_a']:>8.4f} {r['mean_b']:>8.4f} {r['mean_diff']:>+8.4f} "
            f"{r['n_pairs']:>5} {r['p_value']:>8.4f} {r['sig']:>4} {r['winner']:>7}"
        )

    # --- Save CSV ---
    # Save to first run dir's tables/
    tables_dir = run_dirs[0] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "compare_methods.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean_a", "mean_b", "mean_diff", "n_pairs", "statistic", "p_value", "sig", "winner"])
        writer.writeheader()
        writer.writerows(results)
    logger.info(f"\nSaved to {csv_path}")

"""CLI handler for per-model calibration improvement analysis.

Computes the improvement from uncalibrated → calibrated for each model,
averaged across all datasets.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.core.logger import get_logger

logger = get_logger(__name__)


def cmd_per_model_improvement(args):
    """Compare per-model improvement from uncalibrated to calibrated methods."""
    run_dirs = [Path(d) for d in args.run_dirs]
    methods = args.methods  # e.g. ["uncalibrated/zero", "dirichlet/ce_odir/hard/zero", "dirichlet/sce_orcu/hard/zero"]
    method_labels = args.labels or methods

    # Metrics to report
    per_dataset_metrics = ["ece", "unimodality", "rps", "mae"]
    agreement_metrics = ["kappa"]

    # Collect: model -> method -> dataset -> metric_value
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for run_dir in run_dirs:
        ds = run_dir.name.split("_", 3)[-1] if "_" in run_dir.name else run_dir.name

        with open(run_dir / "metrics.json") as f:
            mdata = json.load(f)
        with open(run_dir / "agreement.json") as f:
            adata = json.load(f)

        for model in mdata:
            for method in methods:
                m = mdata.get(model, {}).get(method, {})
                for metric in per_dataset_metrics:
                    val = m.get(metric)
                    if val is not None:
                        data[model][method][ds][metric] = val

                # Agreement metrics
                for metric in agreement_metrics:
                    val = adata.get(method, {}).get("expert_model", {}).get(model, {}).get(metric)
                    if val is not None:
                        data[model][method][ds][metric] = val

    all_metrics = per_dataset_metrics + agreement_metrics
    models = sorted(data.keys())

    # Print header
    logger.info("")
    logger.info("=" * 100)
    logger.info("Per-model calibration improvement (mean across datasets)")
    logger.info("=" * 100)

    for mi, method in enumerate(methods):
        label = method_labels[mi] if mi < len(method_labels) else method
        logger.info(f"\n--- {label} ({method}) ---")

        header = f"{'Model':<30s}"
        for metric in all_metrics:
            header += f" {metric:>12s}"
        header += f" {'N_datasets':>10s}"
        logger.info(header)
        logger.info("-" * len(header))

        for model in models:
            vals = {m: [] for m in all_metrics}
            n_ds = 0
            for ds in data[model][method]:
                n_ds += 1
                for metric in all_metrics:
                    v = data[model][method][ds].get(metric)
                    if v is not None:
                        vals[metric].append(v)

            row = f"{model:<30s}"
            for metric in all_metrics:
                if vals[metric]:
                    row += f" {np.mean(vals[metric]):>12.4f}"
                else:
                    row += f" {'---':>12s}"
            row += f" {n_ds:>10d}"
            logger.info(row)

    # Print improvement table (method[1..n] - method[0])
    if len(methods) >= 2:
        baseline = methods[0]
        baseline_label = method_labels[0] if method_labels else baseline

        for mi in range(1, len(methods)):
            method = methods[mi]
            label = method_labels[mi] if mi < len(method_labels) else method

            logger.info(f"\n--- Improvement: {label} vs {baseline_label} ---")

            header = f"{'Model':<30s}"
            for metric in all_metrics:
                header += f" {'Δ'+metric:>12s}"
            logger.info(header)
            logger.info("-" * len(header))

            model_improvements = {}
            for model in models:
                deltas = {}
                for metric in all_metrics:
                    base_vals = [data[model][baseline][ds].get(metric)
                                 for ds in data[model][baseline] if data[model][baseline][ds].get(metric) is not None]
                    cal_vals = [data[model][method][ds].get(metric)
                                for ds in data[model][method] if data[model][method][ds].get(metric) is not None]
                    if base_vals and cal_vals:
                        deltas[metric] = np.mean(cal_vals) - np.mean(base_vals)
                    else:
                        deltas[metric] = None
                model_improvements[model] = deltas

                row = f"{model:<30s}"
                for metric in all_metrics:
                    d = deltas[metric]
                    if d is not None:
                        row += f" {d:>+12.4f}"
                    else:
                        row += f" {'---':>12s}"
                logger.info(row)

            # Summary row
            logger.info("-" * len(header))
            row = f"{'MEAN'::<30s}"
            for metric in all_metrics:
                vals = [model_improvements[m][metric] for m in models if model_improvements[m].get(metric) is not None]
                if vals:
                    row += f" {np.mean(vals):>+12.4f}"
                else:
                    row += f" {'---':>12s}"
            logger.info(row)

    # CSV output
    if args.output:
        import csv
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "method", "metric", "mean", "n_datasets"])
            for model in models:
                for method in methods:
                    for metric in all_metrics:
                        vals = [data[model][method][ds].get(metric)
                                for ds in data[model][method] if data[model][method][ds].get(metric) is not None]
                        if vals:
                            writer.writerow([model, method, metric, f"{np.mean(vals):.6f}", len(vals)])
        logger.info(f"\nSaved to {out_path}")

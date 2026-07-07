# src/cli/compare.py
"""CLI handler for the compare command."""
from __future__ import annotations

from pathlib import Path

from src.core.logger import get_logger
from src.evaluation.compare import (
    ABLATION_PAIRS,
    compare_ablation,
    compare_calibrated,
    compare_small_large,
    compare_soft_hard,
    compare_zero_few,
    filter_predictions,
    format_ablation_table,
    format_comparison_table,
    load_predictions,
    save_comparison_csv,
)

logger = get_logger(__name__)

SMALL_MODELS = ["qwen3-8b", "mistral-7b-instruct-v3", "gpt-4.1-mini"]
LARGE_MODELS = ["llama-3.3-70b", "qwen3-235b-a22b", "gpt-4o"]

COMPARISON_FUNCS = {
    "zero-few": ("zero_few", compare_zero_few),
    "soft-hard": ("soft_hard", compare_soft_hard),
    "calibrated": ("calibrated", compare_calibrated),
    "small-large": ("small_large", compare_small_large),
}

ABLATION_DIMENSIONS = list(ABLATION_PAIRS.keys())


def cmd_compare(args):
    """Run statistical comparisons on one or more experiment runs."""
    run_dirs = [Path(d) for d in args.run_dir] if isinstance(args.run_dir, list) else [Path(args.run_dir)]
    run_dir = run_dirs[0]
    alpha = args.alpha
    baseline = getattr(args, "baseline", None)
    models_by_size = {"small": SMALL_MODELS, "large": LARGE_MODELS}

    predictions = []
    for rd in run_dirs:
        predictions.extend(load_predictions(rd))
    logger.info(f"Loaded {len(predictions)} prediction records from {len(run_dirs)} dir(s)")

    # Apply filters
    filtered = filter_predictions(
        predictions,
        calibration=args.calibration,
        objective=args.objective,
        target_type=args.target_type,
        learning_mode=args.learning_mode,
    )
    if len(filtered) < len(predictions):
        logger.info(f"Filtered to {len(filtered)} predictions")

    comparisons = list(COMPARISON_FUNCS.keys()) if args.comparison == "all" else [args.comparison]
    per_item_metrics = ["mae", "rmse", "accuracy", "within_1", "rps", "wasserstein_1",
                        "top_prob", "within_1_prob", "ordinal_variance", "interval_width_80"]
    ablation_extra = ["kappa", "spearman", "alpha", "ece", "sce", "ace", "unimodality"]
    if args.metric == "all":
        metrics = per_item_metrics + ablation_extra
    else:
        metrics = [args.metric]

    tables_dir = run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Handle ablation separately — uses mixed-effects, not Wilcoxon
    if args.comparison == "ablation" or args.comparison == "all":
        ablation_dim = getattr(args, "ablation_dimension", "all")
        ablation_a = getattr(args, "ablation_method_a", None)
        ablation_b = getattr(args, "ablation_method_b", None)
        ablation_lm = args.learning_mode or "zero"

        if args.calibration or args.objective or args.target_type:
            logger.warning(
                "--calibration, --objective, and --target-type filters are ignored "
                "for ablation comparisons"
            )

        for metric in metrics:
            results = compare_ablation(
                predictions,
                metric=metric,
                dimension=ablation_dim if not (ablation_a and ablation_b) else None,
                method_a=ablation_a,
                method_b=ablation_b,
                learning_mode=ablation_lm,
                alpha=alpha,
            )
            title = f"Ablation — mixed-effects ({metric.upper()})"
            table = format_ablation_table(results, title)
            logger.info(table)

            csv_name = f"compare_ablation_{metric}.csv"
            csv_path = tables_dir / csv_name
            save_comparison_csv(results, csv_path)
            logger.info(f"Saved {csv_path}")

        if args.comparison == "ablation":
            return

    for comp in comparisons:
        label, func = COMPARISON_FUNCS[comp]
        for metric in per_item_metrics if args.metric == "all" else metrics:
            if comp == "calibrated" and baseline:
                # Include both filtered treatment predictions and unfiltered baseline
                # so the baseline is always available for pairing
                baseline_obj = baseline.removesuffix("/zero").removesuffix("/few")
                preds_for_comp = list(filtered)
                for p in predictions:
                    obj = p["calibration_objective"]
                    if obj == baseline_obj or obj.startswith(baseline_obj + "/"):
                        preds_for_comp.append(p)
                results = func(preds_for_comp, models_by_size, metric, alpha, baseline=baseline)
            else:
                results = func(filtered, models_by_size, metric, alpha)
            title = f"{comp} ({metric.upper()})"
            if baseline and comp == "calibrated":
                title += f" [baseline: {baseline}]"
            table = format_comparison_table(results, title)
            logger.info(table)

            csv_name = f"compare_{label}_{metric}.csv"
            csv_path = tables_dir / csv_name
            save_comparison_csv(results, csv_path)
            logger.info(f"Saved {csv_path}")

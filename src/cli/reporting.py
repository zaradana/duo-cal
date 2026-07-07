# src/cli/reporting.py
"""CLI handlers: report, export, config-schema."""
from __future__ import annotations

import sys
from pathlib import Path

from src.core.logger import get_logger
from src.reporting.output import export_dir, load_agreement_metrics, report_dir

logger = get_logger(__name__)


def cmd_report(args):
    run_dir = Path(args.run_dir)
    agr_metrics = load_agreement_metrics(run_dir)

    # Check for multi-emotion structure (subdirs with metrics.json)
    subdirs = sorted([
        d for d in run_dir.iterdir()
        if d.is_dir() and (d / "metrics.json").exists()
    ])

    if subdirs:
        for subdir in subdirs:
            report_dir(subdir, agr_metrics)
    else:
        # Single-emotion flat structure
        report_dir(run_dir, agr_metrics)


def cmd_export(args):
    """Export publication-ready tables from a completed run."""
    run_dir = Path(args.run_dir)
    agr_metrics = load_agreement_metrics(run_dir)

    # Check for multi-emotion structure (subdirs with metrics.json)
    subdirs = sorted([
        d for d in run_dir.iterdir()
        if d.is_dir() and (d / "metrics.json").exists()
    ])

    if subdirs:
        for subdir in subdirs:
            export_dir(subdir, args.format, agr_metrics)
    elif (run_dir / "metrics.json").exists():
        export_dir(run_dir, args.format, agr_metrics)
    else:
        logger.error(f"No metrics found in {run_dir}")
        sys.exit(1)


def cmd_config_schema(args):
    """Print all config fields with valid options and defaults."""
    from typing import get_args

    from src.data.schemas import (
        VALID_CALIBRATION_METHODS, VALID_DECODERS, VALID_LEARNING_MODES, VALID_OBJECTIVES,
        VALID_TARGET_TYPES,
        CalibrationConfig, DatasetConfig, EvaluationConfig,
        FallbackSamplingConfig, InferenceConfig, ModelConfig, TauSearchConfig,
    )

    adapter_options = sorted(get_args(ModelConfig.model_fields["adapter"].annotation))
    method_options = sorted(get_args(TauSearchConfig.model_fields["method"].annotation))

    sections = [
        ("dataset", [
            ("emotions_config", "str", DatasetConfig().emotions_config, None),
            ("split_ratio", "float", DatasetConfig().split_ratio, None),
            ("seed", "int", DatasetConfig().seed, None),
        ]),
        ("inference", [
            ("greedy_temperature", "float", InferenceConfig().greedy_temperature, None),
            ("max_new_tokens", "int", InferenceConfig().max_new_tokens, None),
            ("max_concurrency", "int", InferenceConfig().max_concurrency, None),
            ("max_retries", "int", InferenceConfig().max_retries, None),
            ("top_logprobs", "int", InferenceConfig().top_logprobs, None),
            ("fallback_sampling.temperature", "float", FallbackSamplingConfig().temperature, None),
            ("fallback_sampling.n_samples", "int", FallbackSamplingConfig().n_samples, None),
            ("learning_modes", "list[str]", list(InferenceConfig().learning_modes), sorted(VALID_LEARNING_MODES)),
        ]),
        ("models[]", [
            ("name", "str", "(required)", None),
            ("adapter", "str", "(required)", adapter_options),
            ("model_id", "str", "(required)", None),
            ("supports_logprobs", "bool", False, None),
            ("reasoning_effort", "str|null", None, ["none", "low", "medium", "high"]),
            ("max_new_tokens", "int|null", None, None),
            ("rpm", "int|null", None, None),
        ]),
        ("calibration", [
            ("methods", "list[str]", list(CalibrationConfig().methods), sorted(VALID_CALIBRATION_METHODS)),
            ("objectives", "list[str]", list(CalibrationConfig().objectives), sorted(VALID_OBJECTIVES)),
            ("target_types", "list[str]", list(CalibrationConfig().target_types), sorted(VALID_TARGET_TYPES)),
            ("soft_nll_sigma", "float", CalibrationConfig().soft_nll_sigma, None),
            ("scalar_binning_n_bins", "int", CalibrationConfig().scalar_binning_n_bins, None),
            ("histogram_binning_n_bins", "int", CalibrationConfig().histogram_binning_n_bins, None),
            ("tau_search.method", "str", TauSearchConfig().method, method_options),
            ("tau_search.grid_values", "list[float]", TauSearchConfig().grid_values, None),
            ("tau_search.refine_step", "float", TauSearchConfig().refine_step, None),
            ("tau_search.refine_max", "float", TauSearchConfig().refine_max, None),
        ]),
        ("evaluation", [
            ("include_greedy", "bool", EvaluationConfig().include_greedy, None),
            ("decoders", "list[str]", list(EvaluationConfig().decoders), sorted(VALID_DECODERS)),
            ("performance_metrics", "list[str]", list(EvaluationConfig().performance_metrics), sorted(["mae", "accuracy", "within_1", "rmse"])),
            ("confidence_metrics", "list[str]", list(EvaluationConfig().confidence_metrics), sorted(["top_prob", "within_1_prob", "ordinal_variance", "interval_width_80"])),
            ("distribution_metrics", "list[str]", list(EvaluationConfig().distribution_metrics), sorted(["soft_nll", "rps", "wasserstein_1", "ece", "sce", "ace"])),
            ("agreement_metrics", "list[str]", list(EvaluationConfig().agreement_metrics), sorted(["kappa", "alpha", "spearman"])),
            ("seed", "int", EvaluationConfig().seed, None),
        ]),
    ]

    logger.info("Experiment Config Schema")
    logger.info("=" * 60)
    for section, fields in sections:
        logger.info(f"\n{section}:")
        for name, type_, default, options in fields:
            line = f"  {name}: {type_}  (default: {default})"
            if options:
                line += f"\n    options: {', '.join(str(o) for o in options)}"
            logger.info(line)
    logger.info("")

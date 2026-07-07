# src/reporting/output.py
"""High-level output helpers: save artifacts, print tables, report/export from disk."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.core.logger import get_logger
from src.reporting.reporting import (
    export_baseline_agreement_csv,
    export_confidence_csv,
    export_model_agreement_csv,
    export_performance_csv,
    export_predictions_jsonl,
    format_baseline_agreement_table,
    format_confidence_table,
    format_model_agreement_table,
    format_performance_table,
    save_config_snapshot,
)

logger = get_logger(__name__)


def save_emotion_artifacts(
    emotion_dir: Path,
    model_metrics: dict,
    all_predictions: list,
    agreement: dict,
    agr_metrics: list[str] | None,
    performance_metrics: list[str] | None = None,
    dist_metrics: list[str] | None = None,
    confidence_metrics: list[str] | None = None,
    config_dump: dict | None = None,
    datasets_config_path: Path | None = None,
) -> None:
    """Save per-emotion artifacts to a directory."""
    emotion_dir.mkdir(parents=True, exist_ok=True)
    if all_predictions:
        export_predictions_jsonl(all_predictions, emotion_dir / "predictions.jsonl")
    (emotion_dir / "metrics.json").write_text(json.dumps(model_metrics, indent=2, default=str))

    perf_names = list(performance_metrics or []) + list(dist_metrics or [])
    export_performance_csv(model_metrics, emotion_dir / "tables" / "performance.csv",
                           metric_names=perf_names or None)
    export_confidence_csv(model_metrics, emotion_dir / "tables" / "confidence.csv",
                          metric_names=confidence_metrics)

    if config_dump is not None:
        save_config_snapshot(config_dump, emotion_dir / "config_snapshot.yaml")
    if datasets_config_path is not None and datasets_config_path.exists():
        import shutil
        shutil.copy2(datasets_config_path, emotion_dir / "datasets.yaml")
    if agreement:
        (emotion_dir / "agreement.json").write_text(
            json.dumps(agreement, indent=2, default=str)
        )
        export_model_agreement_csv(model_metrics, agreement, emotion_dir / "tables" / "model_agreement.csv", metrics=agr_metrics)
        export_baseline_agreement_csv(agreement, emotion_dir / "tables" / "baseline_agreement.csv", metrics=agr_metrics)


def print_emotion_tables(
    emotion: str,
    n_models: int,
    n_items: int,
    model_metrics: dict,
    agreement: dict,
    agr_metrics: list[str] | None,
    performance_metrics: list[str] | None = None,
    dist_metrics: list[str] | None = None,
    confidence_metrics: list[str] | None = None,
    suffix: str = "",
) -> None:
    """Print performance and agreement tables for one emotion."""
    label = f"  {emotion}{suffix} - {n_models} models - {n_items} items"
    logger.info(f"{'=' * 60}")
    logger.info(label)
    logger.info(f"{'=' * 60}")

    perf_names = list(performance_metrics or []) + list(dist_metrics or [])
    logger.info(f"\n{format_performance_table(model_metrics, metric_names=perf_names or None)}")

    conf_table = format_confidence_table(model_metrics, metric_names=confidence_metrics)
    if conf_table:
        logger.info(f"\nConfidence metrics:\n{conf_table}")

    if agreement:
        model_agr_table = format_model_agreement_table(model_metrics, agreement, metrics=agr_metrics)
        if model_agr_table:
            logger.info(f"\n{model_agr_table}")
        baseline_table = format_baseline_agreement_table(agreement, metrics=agr_metrics)
        if baseline_table:
            logger.info(f"\n{baseline_table}")


def load_agreement_metrics(run_dir: Path) -> list[str] | None:
    """Load agreement_metrics from config snapshot, if available."""
    snapshot = run_dir / "config_snapshot.yaml"
    if snapshot.exists():
        data = yaml.safe_load(snapshot.read_text())
        metrics = (data.get("evaluation") or {}).get("agreement_metrics")
        return metrics if metrics else None
    return None


def report_dir(run_dir: Path, agr_metrics: list[str] | None) -> None:
    """Print tables from a single metrics directory."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return
    model_metrics = json.loads(metrics_path.read_text())
    agreement_path = run_dir / "agreement.json"
    agreement = json.loads(agreement_path.read_text()) if agreement_path.exists() else None
    label = run_dir.name
    logger.info(f"\n{'=' * 60}")
    logger.info(f"  {label}")
    logger.info(f"{'=' * 60}")
    logger.info(f"\n{format_performance_table(model_metrics)}")
    if agreement:
        model_agr_table = format_model_agreement_table(model_metrics, agreement, metrics=agr_metrics)
        if model_agr_table:
            logger.info(f"\n{model_agr_table}")
        baseline_table = format_baseline_agreement_table(agreement, metrics=agr_metrics)
        if baseline_table:
            logger.info(f"\n{baseline_table}")


def export_dir(export_path: Path, fmt: str, agr_metrics: list[str] | None) -> None:
    """Export tables from a single metrics directory."""
    metrics_path = export_path / "metrics.json"
    if not metrics_path.exists():
        return
    model_metrics = json.loads(metrics_path.read_text())

    agreement_path = export_path / "agreement.json"
    agreement = json.loads(agreement_path.read_text()) if agreement_path.exists() else None

    if fmt == "csv":
        export_performance_csv(model_metrics, export_path / "tables" / "performance.csv")
        logger.info(f"Exported performance table to {export_path / 'tables' / 'performance.csv'}")
        if agreement:
            export_model_agreement_csv(model_metrics, agreement, export_path / "tables" / "model_agreement.csv", metrics=agr_metrics)
            logger.info(f"Exported model agreement to {export_path / 'tables' / 'model_agreement.csv'}")
            export_baseline_agreement_csv(agreement, export_path / "tables" / "baseline_agreement.csv", metrics=agr_metrics)
            logger.info(f"Exported baseline agreement to {export_path / 'tables' / 'baseline_agreement.csv'}")
    elif fmt == "latex":
        from src.reporting.reporting import (
            export_performance_latex, export_confidence_latex,
            export_baseline_agreement_latex, export_model_agreement_latex,
        )
        export_performance_latex(model_metrics, export_path / "tables" / "performance.tex")
        logger.info(f"Exported LaTeX performance table to {export_path / 'tables' / 'performance.tex'}")
        export_confidence_latex(model_metrics, export_path / "tables" / "confidence.tex")
        logger.info(f"Exported LaTeX confidence table to {export_path / 'tables' / 'confidence.tex'}")
        if agreement:
            export_model_agreement_latex(model_metrics, agreement, export_path / "tables" / "model_agreement.tex", metrics=agr_metrics)
            logger.info(f"Exported LaTeX model agreement to {export_path / 'tables' / 'model_agreement.tex'}")
            export_baseline_agreement_latex(agreement, export_path / "tables" / "baseline.tex", metrics=agr_metrics)
            logger.info(f"Exported LaTeX baseline agreement to {export_path / 'tables' / 'baseline.tex'}")
    else:
        out_path = export_path / "tables" / "metrics.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(model_metrics, indent=2))
        logger.info(f"Exported to {out_path}")

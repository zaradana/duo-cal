# src/pipeline/orchestrator.py
"""Orchestrator: emotion-loop logic shared by cmd_run."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from src.adapters.base import ModelAdapter
from src.core.logger import get_logger
from src.data.cache import InferenceCache
from src.data.dataset import DatasetLoader, assign_splits, select_exemplars
from src.data.reference import ensure_reference
from src.data.schemas import ExperimentConfig
from src.inference.inference import InferenceOrchestrator
from src.pipeline.pipeline import evaluate_model, run_baseline_agreement, run_model_agreement
from src.reporting.output import print_emotion_tables, save_emotion_artifacts

logger = get_logger(__name__)


def _save_exemplars(exemplars, output_dir):
    import json as _json
    output_dir.mkdir(parents=True, exist_ok=True)
    data = [
        {"item_id": e["item"].item_id, "sentence": e["item"].sentence, "score": e["score"]}
        for e in exemplars
    ]
    (output_dir / "few_shot_exemplars.json").write_text(
        _json.dumps(data, indent=2, ensure_ascii=False)
    )


def run_emotion_loop(
    config: ExperimentConfig,
    loader: DatasetLoader,
    emotions: list[str],
    adapters: list[ModelAdapter],
    cache: InferenceCache,
    output_dir: Path,
) -> None:
    """Run inference + calibration + evaluation for each emotion.

    This is the core loop from cmd_run — handles single and multi-emotion
    runs including pooled combined evaluation.
    """
    agr_metrics = config.evaluation.agreement_metrics if config.evaluation.agreement_metrics else None
    multi_emotion = len(emotions) > 1

    # Validate label spaces match for pooled combined evaluation
    if multi_emotion:
        label_ranges = set(
            (loader.registry.datasets[s].label_min, loader.registry.datasets[s].label_max)
            for s in emotions
        )
        if len(label_ranges) > 1:
            ranges_str = ", ".join(
                f"{s}: {loader.registry.datasets[s].label_min}-{loader.registry.datasets[s].label_max}"
                for s in emotions
            )
            logger.error("Cannot pool datasets with different label spaces: %s", ranges_str)
            sys.exit(1)

    # Accumulators for pooled combined evaluation
    pooled_items: list = []
    pooled_results: dict[str, list] = {}
    pooled_greedy: dict[str, list] = {}
    total_items = 0

    for emotion in emotions:
        emotion_dir = loader.data_dir / emotion
        emotion_config = loader.registry.datasets[emotion]

        # Auto-ingest external datasets that haven't been downloaded yet
        if emotion_config.source and not (emotion_dir / "reference.csv").exists():
            from src.data.ingest import ingest_dataset
            logger.info(f"Auto-ingesting {emotion} from {emotion_config.source}...")
            ingest_dataset(emotion, emotion_config, loader.data_dir, seed=config.dataset.seed)

        ensure_reference(emotion_dir, emotion_config.experts[0])

        items = loader.load_emotion(emotion)
        if "few_shot" in config.inference.learning_modes:
            exemplars, items = select_exemplars(
                items, label_min=emotion_config.label_min,
                label_max=emotion_config.label_max, seed=config.dataset.seed,
                emotion_dir=emotion_dir,
            )
        else:
            exemplars = []
        assign_splits(items, config.dataset.split_ratio, config.dataset.seed)
        total_items += len(items)

        emotion_out = output_dir / emotion if multi_emotion else output_dir
        _save_exemplars(exemplars, emotion_out)

        # {model: {row_label: metrics}}
        model_metrics: dict[str, dict[str, dict[str, float]]] = {}
        all_predictions = []
        # {row_label: {model: [pred_per_item]}}
        per_label_model_preds: dict[str, dict[str, list[int]]] = {}

        for mode in config.inference.learning_modes:
            few_shot_examples = None
            if mode == "few_shot":
                few_shot_examples = [
                    {"sentence": e["item"].sentence, "score": e["score"]}
                    for e in exemplars
                ]

            orch = InferenceOrchestrator(
                cache=cache,
                prompt_template_path=Path(emotion_config.prompt_template),
                few_shot_examples=few_shot_examples,
            )
            all_results = asyncio.run(orch.run_all(adapters, items, config.inference))
            mode_suffix = "zero" if mode == "zero_shot" else "few"

            for adapter, results in zip(adapters, all_results):
                greedy = orch.get_greedy_results(adapter, items) if config.evaluation.include_greedy else None
                model_rows, predictions, per_label_preds = evaluate_model(
                    items, results, config, emotion, adapter.name,
                    output_dir=emotion_out,
                    greedy_results=greedy,
                    cache=cache,
                    learning_mode=mode_suffix,
                )
                if model_rows:
                    model_metrics.setdefault(adapter.name, {}).update(model_rows)
                all_predictions.extend(predictions)
                for label, preds in per_label_preds.items():
                    per_label_model_preds.setdefault(label, {})[adapter.name] = preds

                # Accumulate for pooled combined evaluation (raw results once, on first mode)
                if multi_emotion and mode == config.inference.learning_modes[0]:
                    pooled_results.setdefault(adapter.name, []).extend(results)
                    if config.evaluation.include_greedy:
                        pooled_greedy.setdefault(adapter.name, []).extend(
                            greedy if greedy is not None else [None] * len(items)
                        )

        # Run agreement
        agreement: dict[str, dict] = {}
        if config.evaluation.agreement_metrics:
            baseline = run_baseline_agreement(items)
            if baseline:
                agreement["baseline"] = baseline
            for label, model_preds in per_label_model_preds.items():
                agr = run_model_agreement(items, model_preds)
                if agr:
                    agreement[label] = agr

        print_emotion_tables(
            emotion, len(adapters), len(items),
            model_metrics, agreement, agr_metrics,
            performance_metrics=config.evaluation.performance_metrics,
            dist_metrics=config.evaluation.distribution_metrics,
            confidence_metrics=config.evaluation.confidence_metrics,
        )

        # Save per-emotion artifacts
        save_emotion_artifacts(
            emotion_out, model_metrics, all_predictions,
            agreement, agr_metrics,
            performance_metrics=config.evaluation.performance_metrics,
            dist_metrics=config.evaluation.distribution_metrics,
            confidence_metrics=config.evaluation.confidence_metrics,
            config_dump={**config.model_dump(), "data_dir": str(loader.data_dir)},
            datasets_config_path=Path(config.dataset.emotions_config),
        )

        if multi_emotion:
            pooled_items.extend(items)

    # Pooled combined evaluation: calibrate and evaluate on combined data
    if multi_emotion:
        combined_model_metrics: dict[str, dict[str, dict[str, float]]] = {}
        all_combined_predictions: list[dict] = []
        combined_per_label_preds: dict[str, dict[str, list[int]]] = {}

        for mode in config.inference.learning_modes:
            mode_suffix = "zero" if mode == "zero_shot" else "few"
            for adapter in adapters:
                c_greedy = pooled_greedy.get(adapter.name) if config.evaluation.include_greedy else None
                model_rows, predictions, per_label_preds = evaluate_model(
                    pooled_items, pooled_results[adapter.name],
                    config, "combined", adapter.name,
                    output_dir=output_dir / "combined",
                    greedy_results=c_greedy,
                    learning_mode=mode_suffix,
                )
                if model_rows:
                    combined_model_metrics.setdefault(adapter.name, {}).update(model_rows)
                all_combined_predictions.extend(predictions)
                for label, preds in per_label_preds.items():
                    combined_per_label_preds.setdefault(label, {})[adapter.name] = preds

        combined_agreement: dict[str, dict] = {}
        if config.evaluation.agreement_metrics:
            baseline = run_baseline_agreement(pooled_items)
            if baseline:
                combined_agreement["baseline"] = baseline
            for label, model_preds in combined_per_label_preds.items():
                agr = run_model_agreement(pooled_items, model_preds)
                if agr:
                    combined_agreement[label] = agr

        print_emotion_tables(
            "ALL (pooled)", len(adapters), total_items,
            combined_model_metrics, combined_agreement, agr_metrics,
            performance_metrics=config.evaluation.performance_metrics,
            dist_metrics=config.evaluation.distribution_metrics,
            confidence_metrics=config.evaluation.confidence_metrics,
        )
        save_emotion_artifacts(
            output_dir / "combined", combined_model_metrics, all_combined_predictions,
            combined_agreement, agr_metrics,
            performance_metrics=config.evaluation.performance_metrics,
            dist_metrics=config.evaluation.distribution_metrics,
            confidence_metrics=config.evaluation.confidence_metrics,
            config_dump={**config.model_dump(), "data_dir": str(loader.data_dir)},
            datasets_config_path=Path(config.dataset.emotions_config),
        )

    logger.info(f"Results saved to {output_dir}")

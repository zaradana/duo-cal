# src/cli/evaluate.py
"""CLI handler: re-evaluate from cached inference results."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from pathlib import Path

from src.adapters.factory import build_adapters
from src.core.env import load_dotenv
from src.core.logger import get_logger
from src.data.cache import InferenceCache
from src.data.dataset import DatasetLoader, assign_splits, select_exemplars
from src.data.reference import ensure_reference
from src.data.schemas import ExperimentConfig
from src.inference.inference import InferenceOrchestrator
from src.pipeline.pipeline import evaluate_model, run_baseline_agreement, run_model_agreement
from src.reporting.output import print_emotion_tables, save_emotion_artifacts

logger = get_logger(__name__)


def cmd_evaluate(args):
    """Re-evaluate from cached inference results (no API calls)."""
    load_dotenv()
    config = ExperimentConfig.from_yaml(Path(args.config))

    loader = DatasetLoader(
        emotions_config=Path(config.dataset.emotions_config),
        split_ratio=config.dataset.split_ratio,
        seed=config.dataset.seed,
    )

    emotions = loader.resolve_datasets(args.dataset)

    adapters = build_adapters(config)
    if args.model:
        adapters = [a for a in adapters if a.name == args.model]
    cache = InferenceCache()
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("output") / run_id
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

    mode_suffixes = {"zero_shot": "zero", "few_shot": "few"}

    # Accumulators for pooled combined evaluation
    pooled_items: list = []
    pooled_adapter_items: dict[str, list] = {}
    pooled_adapter_results: dict[str, list] = {}
    pooled_adapter_greedy: dict[str, list] = {}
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
        exemplars, items = select_exemplars(
            items, label_min=emotion_config.label_min,
            label_max=emotion_config.label_max, seed=config.dataset.seed,
            emotion_dir=emotion_dir,
        )
        assign_splits(items, config.dataset.split_ratio, config.dataset.seed)
        total_items += len(items)

        model_metrics: dict[str, dict[str, dict[str, float]]] = {}
        all_predictions = []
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
            mode_suffix = mode_suffixes[mode]

            # Load from cache only — no API calls, skip missing items
            adapter_items_map: dict[str, list] = {}
            adapter_data: list[tuple] = []
            for adapter in adapters:
                filtered_items = []
                results = []
                for item in items:
                    cached = cache.get(adapter.name, item.emotion, orch.prompt_version, item.item_id)
                    if cached is not None:
                        filtered_items.append(item)
                        results.append(cached)
                skipped = len(items) - len(filtered_items)
                if skipped > 0:
                    logger.warning("Skipped %d items with no cache for %s (%s)", skipped, adapter.name, mode)
                adapter_data.append((adapter, filtered_items, results))
                adapter_items_map[adapter.name] = filtered_items

            for adapter, adapter_items, results in adapter_data:
                if not adapter_items:
                    logger.warning("No cached items for %s (%s) — skipping", adapter.name, mode)
                    continue
                greedy = orch.get_greedy_results(adapter, adapter_items) if config.evaluation.include_greedy else None
                model_rows, predictions, per_label_preds = evaluate_model(
                    adapter_items, results, config, emotion, adapter.name,
                    output_dir=output_dir / emotion if multi_emotion else output_dir,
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
                    pooled_adapter_items.setdefault(adapter.name, []).extend(adapter_items)
                    pooled_adapter_results.setdefault(adapter.name, []).extend(results)
                    if config.evaluation.include_greedy:
                        pooled_adapter_greedy.setdefault(adapter.name, []).extend(
                            greedy if greedy is not None else [None] * len(adapter_items)
                        )

        # Agreement requires aligned items across all adapters — use intersection
        agreement: dict[str, dict] = {}
        if config.evaluation.agreement_metrics and adapter_items_map:
            # Baseline is model-independent — use the full item set
            baseline = run_baseline_agreement(items)
            if baseline:
                agreement["baseline"] = baseline
            non_empty = [
                {it.item_id for it in ad_items}
                for ad_items in adapter_items_map.values() if ad_items
            ]
            common_ids = set.intersection(*non_empty) if non_empty else set()
            common_items = [it for it in items if it.item_id in common_ids]
            if common_items:
                common_preds: dict[str, dict[str, list[int]]] = {}
                for label, model_preds in per_label_model_preds.items():
                    common_preds[label] = {}
                    for model_name, preds in model_preds.items():
                        ad_items = adapter_items_map[model_name]
                        common_preds[label][model_name] = [
                            p for it, p in zip(ad_items, preds)
                            if it.item_id in common_ids
                        ]
                for label, model_preds in common_preds.items():
                    agr = run_model_agreement(common_items, model_preds,
                                              seed=config.dataset.seed)
                    if agr:
                        agreement[label] = agr

        print_emotion_tables(
            emotion, len(adapters), len(items),
            model_metrics, agreement, agr_metrics,
            performance_metrics=config.evaluation.performance_metrics,
            dist_metrics=config.evaluation.distribution_metrics,
            confidence_metrics=config.evaluation.confidence_metrics,
            suffix=" (from cache)",
        )

        emotion_out = output_dir / emotion if multi_emotion else output_dir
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
            mode_suffix = mode_suffixes[mode]
            for adapter in adapters:
                items_pool = pooled_adapter_items.get(adapter.name, [])
                results_pool = pooled_adapter_results.get(adapter.name, [])
                if not items_pool:
                    continue
                c_greedy = pooled_adapter_greedy.get(adapter.name) if config.evaluation.include_greedy else None
                model_rows, predictions, per_label_preds = evaluate_model(
                    items_pool, results_pool,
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

            # Model agreement: intersect items across adapters for alignment
            non_empty = [
                {it.item_id for it in pooled_adapter_items.get(a.name, [])}
                for a in adapters if pooled_adapter_items.get(a.name)
            ]
            common_ids = set.intersection(*non_empty) if non_empty else set()
            common_items = [it for it in pooled_items if it.item_id in common_ids]
            if common_items:
                common_preds: dict[str, dict[str, list[int]]] = {}
                for label, model_preds in combined_per_label_preds.items():
                    common_preds[label] = {}
                    for model_name, preds in model_preds.items():
                        ad_items = pooled_adapter_items[model_name]
                        common_preds[label][model_name] = [
                            p for it, p in zip(ad_items, preds)
                            if it.item_id in common_ids
                        ]
                for label, model_preds in common_preds.items():
                    agr = run_model_agreement(common_items, model_preds)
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

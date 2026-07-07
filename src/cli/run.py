# src/cli/run.py
"""CLI handler: run inference + evaluation pipeline."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from src.adapters.factory import build_adapters
from src.core.env import load_dotenv, validate_api_keys
from src.core.logger import get_logger
from src.data.cache import InferenceCache
from src.data.dataset import DatasetLoader
from src.data.schemas import ExperimentConfig
from src.pipeline.orchestrator import run_emotion_loop

logger = get_logger(__name__)


def cmd_run(args):
    load_dotenv()
    config = ExperimentConfig.from_yaml(Path(args.config))

    # Validate API keys before starting long inference runs
    adapter_types = [mc.adapter for mc in config.models]
    missing = validate_api_keys(adapter_types)
    if missing:
        logger.error(f"Missing API keys: {', '.join(missing)}. Set them in .env or environment.")
        sys.exit(1)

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
    dataset_suffix = args.dataset.replace(",", "_")
    run_id = args.run_id or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{dataset_suffix}"
    output_dir = Path("output") / run_id

    run_emotion_loop(config, loader, emotions, adapters, cache, output_dir)

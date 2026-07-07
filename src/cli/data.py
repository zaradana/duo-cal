# src/cli/data.py
"""CLI handlers: reference, ingest, publish."""
from __future__ import annotations

import sys
from pathlib import Path

from src.core.env import load_dotenv
from src.core.logger import get_logger
from src.data.reference import REFERENCE_FILENAME, apply_reference, create_reference

logger = get_logger(__name__)


def cmd_reference(args):
    csv_path = Path(args.csv).resolve()
    if not csv_path.exists():
        logger.error(f"File not found: {csv_path}")
        sys.exit(1)

    emotion_dir = csv_path.parent
    ref_path = emotion_dir / REFERENCE_FILENAME

    if ref_path.exists() and not args.create:
        apply_reference(csv_path)
    else:
        create_reference(csv_path)
        apply_reference(csv_path)

        if args.apply_all:
            for other in emotion_dir.glob("*.csv"):
                if other.name == REFERENCE_FILENAME or other == csv_path:
                    continue
                apply_reference(other)


def cmd_ingest(args):
    from src.data.ingest import ingest_dataset
    from src.data.schemas import EmotionRegistry

    registry = EmotionRegistry.from_yaml(Path(args.datasets_config))
    if args.dataset not in registry.datasets:
        logger.error(f"Unknown emotion: {args.dataset!r}")
        sys.exit(1)

    config = registry.datasets[args.dataset]
    data_dir = Path(args.data_dir)
    try:
        out = ingest_dataset(
            args.dataset, config, data_dir,
            seed=args.seed, force=args.force,
        )
        logger.info(f"Ingested {args.dataset} → {out}")
    except FileExistsError as e:
        logger.error(str(e))
        sys.exit(1)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)


def cmd_publish(args) -> None:
    import os
    from src.data.schemas import SubmissionConfig
    from src.cli.publish import publish_dataset

    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit(
            "Error: HuggingFace token required. Set HF_TOKEN in .env or environment."
        )

    config = SubmissionConfig.from_yaml(args.config)
    publish_dataset(config, token=token, make_public=args.make_public)
    logger.info(f"Published to https://huggingface.co/datasets/{config.repo}")
    logger.info("Local Croissant metadata saved to output/submission/croissant.json")
    logger.info("Attach output/submission/croissant.json to your OpenReview submission.")

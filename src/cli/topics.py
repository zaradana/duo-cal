"""CLI handler: topic-extract."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from src.core.env import load_dotenv
from src.core.logger import get_logger

logger = get_logger(__name__)


def cmd_topic_extract(args):
    load_dotenv()
    data_dir = Path(args.data_dir).resolve()

    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    from src.topics.extraction import run_topic_extraction
    asyncio.run(run_topic_extraction(data_dir=data_dir))

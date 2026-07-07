"""CLI handler for annotator rating spread analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.logger import get_logger
from src.data.dataset import DatasetLoader

logger = get_logger(__name__)

MULTI_RATER = ["asap_set1", "asap_set3", "asap_set5", "csc", "paraphrase"]


def cmd_annotator_spread(args):
    """Report annotator rating spread across multi-rater datasets."""
    loader = DatasetLoader(
        emotions_config=Path(args.datasets_config),
        split_ratio=0.5,
        seed=42,
    )

    logger.info(f"{'Dataset':15s}  {'K':>2s}  {'Raters':>6s}  {'Items':>5s}  "
                f"{'Mean':>5s}  {'Med':>4s}  {'Max':>4s}  "
                f"{'≤K/2':>8s}  {'≤K/3':>8s}")
    logger.info("-" * 72)

    datasets = args.datasets if args.datasets else MULTI_RATER

    for ds in datasets:
        items = loader.load_emotion(ds)
        K = items[0].label_k
        ranges = []
        n_raters = set()

        for item in items:
            if len(item.expert_ratings) < 2:
                continue
            n_raters.add(len(item.expert_ratings))
            ratings = list(item.expert_ratings.values())
            ranges.append(max(ratings) - min(ratings))

        if not ranges:
            logger.info(f"{ds:15s}  {K:2d}  (single-rater, skipped)")
            continue

        ranges = np.array(ranges)
        n = len(ranges)
        t_half = max(2, K // 2)
        t_third = max(2, K // 3)
        n_half = int(np.sum(ranges <= t_half))
        n_third = int(np.sum(ranges <= t_third))
        rater_str = "-".join(str(r) for r in sorted(n_raters))

        logger.info(f"{ds:15s}  {K:2d}  {rater_str:>6s}  {n:5d}  "
                    f"{ranges.mean():5.1f}  {np.median(ranges):4.0f}  {ranges.max():4.0f}  "
                    f"{n_half:3d}/{n:<3d}  {n_third:3d}/{n:<3d}")

    logger.info("")
    logger.info("Spread = max(ratings) - min(ratings) per item.")
    logger.info("≤K/2: items where all raters agree within half the scale.")
    logger.info("≤K/3: items where all raters agree within a third of the scale.")

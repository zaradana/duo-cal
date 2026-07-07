"""CLI handler: inclusion screening."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path

from src.core.env import load_dotenv
from src.core.logger import get_logger
from src.screening.criteria import list_constructs, load_criteria, CONSTRUCTS
from src.screening.bigquery import fetch_texts
from src.screening.evaluator import EvalCache, screen_construct, screen_universal

logger = get_logger(__name__)


async def _run_all(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    criteria_dir = Path(args.criteria_dir)

    # Single shared cache — loads from disk (JSONL + CSVs), writes all new evals to JSONL
    cache = EvalCache()
    cache.load(output_dir)

    # Shared BQ fetch with dedup lock
    bq_cache: dict[tuple[int, int], list[dict]] = {}
    bq_lock = asyncio.Lock()

    async def shared_fetch(offset: int, limit: int) -> list[dict]:
        key = (offset, limit)
        async with bq_lock:
            if key not in bq_cache:
                bq_cache[key] = await asyncio.to_thread(fetch_texts, offset=offset, limit=limit)
            return bq_cache[key]

    try:
        if args.construct == "universal":
            min_constructs = math.ceil(len(CONSTRUCTS) * args.min_construct_pct)
            logger.info(f"Running universal screening (text must qualify for {min_constructs}+ of {len(CONSTRUCTS)} constructs, {args.min_construct_pct:.0%} threshold)")
            await screen_universal(
                output_dir=output_dir,
                criteria_dir=criteria_dir,
                fetch_fn=shared_fetch,
                model_id=args.model,
                concurrency=args.concurrency,
                target_qualifying=args.target,
                batch_size=args.batch_size,
                start_offset=args.offset,
                cache=cache,
                min_constructs=min_constructs,
            )
            return

        constructs = list_constructs() if args.construct == "all" else [args.construct]
        n = len(constructs)
        per_construct_concurrency = max(2, args.concurrency // n)
        logger.info(
            f"Running {n} construct(s) in parallel, {per_construct_concurrency} concurrent API calls each"
        )

        tasks = []
        for construct in constructs:
            criteria = load_criteria(construct, docs_dir=criteria_dir)
            tasks.append(
                screen_construct(
                    construct=construct,
                    criteria=criteria,
                    output_dir=output_dir,
                    fetch_fn=shared_fetch,
                    model_id=args.model,
                    concurrency=per_construct_concurrency,
                    target_qualifying=args.target,
                    batch_size=args.batch_size,
                    start_offset=args.offset,
                    cache=cache,
                )
            )

        await asyncio.gather(*tasks)
        logger.info(f"All constructs complete. Cache size: {len(cache)} evaluations.")

        # Run universal after individual constructs if requested
        if args.include_universal:
            min_constructs = math.ceil(len(CONSTRUCTS) * args.min_construct_pct)
            logger.info(f"Running universal screening with fully populated cache ({min_constructs}+ of {len(CONSTRUCTS)} constructs)")
            await screen_universal(
                output_dir=output_dir,
                criteria_dir=criteria_dir,
                fetch_fn=shared_fetch,
                model_id=args.model,
                concurrency=args.concurrency,
                target_qualifying=args.target,
                batch_size=args.batch_size,
                start_offset=args.offset,
                cache=cache,
                min_constructs=min_constructs,
            )
    finally:
        pass


def cmd_screen(args):
    load_dotenv()
    asyncio.run(_run_all(args))

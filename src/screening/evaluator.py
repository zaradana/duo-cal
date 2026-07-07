"""Evaluate texts against inclusion criteria using Gemini Flash."""
from __future__ import annotations

import asyncio
import csv
import json
import re
from pathlib import Path

from google import genai
from google.genai import types

from src.core.logger import get_logger
from src.screening.criteria import CONSTRUCT_MAX_LEVEL, CONSTRUCTS, load_criteria

logger = get_logger(__name__)

SYSTEM_PROMPT = """\
You are a clinical psychology researcher screening texts for inclusion in a \
{construct} measurement dataset.

Your task: read the text below and decide whether it qualifies for the \
{construct} construct based on the inclusion criteria provided.

## Inclusion Criteria

{criteria}

## Instructions

1. Read the text carefully.
2. Decide if it qualifies based on the inclusion/exclusion criteria above.
3. If it does NOT qualify, assign level 0.
4. If it qualifies, assign the appropriate level (1-{max_level}).
5. Respond with ONLY a JSON object — no other text:

{{"level": <int 0-{max_level}>, "reasoning": "<1-2 sentence explanation>"}}
"""


def _build_prompt(text: str, construct: str, criteria: str) -> str:
    max_level = CONSTRUCT_MAX_LEVEL[construct]
    system = SYSTEM_PROMPT.format(
        construct=construct.replace("_", " "),
        criteria=criteria,
        max_level=max_level,
    )
    return f"{system}\n\n## Text to evaluate\n\n\"{text}\""


def _parse_response(raw: str, max_level: int) -> dict | None:
    """Parse JSON from Gemini response. Returns dict with level/reasoning or None."""
    try:
        obj = json.loads(raw.strip())
        if isinstance(obj.get("level"), int) and 0 <= obj["level"] <= max_level:
            return {"level": obj["level"], "reasoning": obj.get("reasoning", "")}
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r'\{[^{}]*"level"\s*:\s*\d+[^{}]*\}', raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj.get("level"), int) and 0 <= obj["level"] <= max_level:
                return {"level": obj["level"], "reasoning": obj.get("reasoning", "")}
        except json.JSONDecodeError:
            pass

    logger.warning(f"Failed to parse response: {raw[:200]}")
    return None


def _write_meta(meta_path: Path, construct: str, qualifying: int,
                rows_scanned: int, current_offset: int) -> None:
    """Write/update metadata file."""
    meta_path.write_text(
        f"construct: {construct}\n"
        f"qualifying: {qualifying}\n"
        f"rows_scanned: {rows_scanned}\n"
        f"resume_offset: {current_offset + rows_scanned}\n"
    )


class EvalCache:
    """In-memory cache for (text, construct) → result, shared across coroutines.

    Loads qualifying texts from per-construct CSVs. Any text within the
    scanned range that is NOT in the CSV is inferred as level 0 (the CSV
    only stores qualifying rows, so absence = rejection).
    """

    def __init__(self):
        self._store: dict[tuple[str, str], dict] = {}
        # Per-construct: set of qualifying texts + scanned offset range
        self._qualifying_texts: dict[str, set[str]] = {}
        self._scanned_offsets: dict[str, int] = {}  # construct → resume_offset

    def get(self, text: str, construct: str) -> dict | None:
        return self._store.get((text, construct))

    def put(self, text: str, construct: str, result: dict) -> None:
        self._store[(text, construct)] = result

    def __len__(self) -> int:
        return len(self._store)

    def infer_from_csv(self, text: str, construct: str) -> dict | None:
        """If the construct was already scanned and this text isn't qualifying, it's level 0."""
        if construct not in self._qualifying_texts:
            return None
        if text in self._qualifying_texts[construct]:
            return None  # it's qualifying — should already be in _store
        # Text was in the scanned range but not in CSV → level 0
        return {"level": 0, "reasoning": ""}

    def load(self, output_dir: Path) -> int:
        """Load per-construct CSVs + meta files. Returns entries loaded."""
        loaded = 0

        for construct in CONSTRUCTS:
            # Load meta to know scan range
            meta_path = output_dir / f"{construct}_meta.txt"
            if meta_path.exists():
                for line in meta_path.read_text().splitlines():
                    if line.startswith("resume_offset:"):
                        self._scanned_offsets[construct] = int(line.split(":")[1].strip())

            # Load qualifying texts from CSV
            csv_path = output_dir / f"{construct}.csv"
            if not csv_path.exists():
                continue
            qualifying = set()
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    text = row.get("text", "")
                    level = row.get("level", "")
                    if text and level:
                        self._store[(text, construct)] = {
                            "level": int(level),
                            "reasoning": row.get("reasoning", ""),
                        }
                        qualifying.add(text)
                        loaded += 1
            self._qualifying_texts[construct] = qualifying

        logger.info(
            f"Cache loaded {loaded} qualifying entries from CSVs. "
            f"Constructs with scan data: {list(self._scanned_offsets.keys())}"
        )
        return loaded


async def _call_gemini(
    client: genai.Client,
    semaphore: asyncio.Semaphore,
    text: str,
    construct: str,
    criteria: str,
    model_id: str,
    cache: EvalCache,
) -> tuple[str, dict | None]:
    """Evaluate a single text against a construct. Checks cache first."""
    cached = cache.get(text, construct)
    if cached is not None:
        return text, cached

    # If construct was already scanned and text isn't in CSV → level 0
    inferred = cache.infer_from_csv(text, construct)
    if inferred is not None:
        cache.put(text, construct, inferred)
        return text, inferred

    max_level = CONSTRUCT_MAX_LEVEL[construct]
    prompt = _build_prompt(text, construct, criteria)
    async with semaphore:
        try:
            config = types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=256,
                response_mime_type="application/json",
            )
            if "pro" not in model_id.lower():
                config.thinking_config = types.ThinkingConfig(thinking_budget=0)
            response = await client.aio.models.generate_content(
                model=model_id,
                contents=prompt,
                config=config,
            )
            raw = ""
            try:
                raw = response.text or ""
            except (ValueError, AttributeError):
                for cand in (response.candidates or []):
                    for part in cand.content.parts:
                        if part.text:
                            raw = part.text.strip()
                            break
                    if raw:
                        break
            result = _parse_response(raw, max_level)
            if result is not None:
                cache.put(text, construct, result)
            return text, result
        except Exception as e:
            logger.warning(f"[{construct}] Gemini API error: {e}")
            return text, None


async def screen_construct(
    construct: str,
    criteria: str,
    output_dir: Path,
    *,
    fetch_fn,
    model_id: str = "gemini-2.5-flash",
    concurrency: int = 5,
    target_qualifying: int = 300,
    batch_size: int = 2000,
    start_offset: int = 0,
    cache: EvalCache | None = None,
) -> None:
    """Screen texts for a single construct with auto-pagination and streaming CSV writes."""
    client = genai.Client()
    semaphore = asyncio.Semaphore(concurrency)
    cache = cache or EvalCache()

    csv_path = output_dir / f"{construct}.csv"
    meta_path = output_dir / f"{construct}_meta.txt"

    # Resume from existing progress if available
    existing_count = 0
    if start_offset == 0 and meta_path.exists():
        for line in meta_path.read_text().splitlines():
            if line.startswith("resume_offset:"):
                start_offset = int(line.split(":")[1].strip())
            elif line.startswith("qualifying:"):
                existing_count = int(line.split(":")[1].strip())
        if start_offset > 0:
            logger.info(f"[{construct}] Resuming from offset={start_offset}, {existing_count} already qualifying")

    qualifying_count = existing_count
    total_scanned = 0
    errors = 0
    offset = start_offset

    if csv_path.exists() and existing_count > 0:
        csv_file = open(csv_path, "a", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=["text", "level", "reasoning"])
    else:
        csv_file = open(csv_path, "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=["text", "level", "reasoning"])
        writer.writeheader()

    try:
        while qualifying_count < target_qualifying:
            rows = await fetch_fn(offset=offset, limit=batch_size)
            if not rows:
                logger.warning(f"[{construct}] BigQuery returned 0 rows at offset={offset}. Stopping.")
                break

            texts = [r["text"] for r in rows]
            logger.info(f"[{construct}] Fetched {len(texts)} rows (offset={offset})")

            chunk_size = concurrency * 3
            for i in range(0, len(texts), chunk_size):
                if qualifying_count >= target_qualifying:
                    break

                chunk = texts[i : i + chunk_size]
                tasks = [
                    _call_gemini(client, semaphore, t, construct, criteria, model_id, cache)
                    for t in chunk
                ]
                results = await asyncio.gather(*tasks)

                for text, result in results:
                    total_scanned += 1
                    if result is None:
                        errors += 1
                        continue
                    if result["level"] > 0:
                        row = {"text": text, "level": result["level"], "reasoning": result["reasoning"]}
                        writer.writerow(row)
                        csv_file.flush()
                        qualifying_count += 1
                        if qualifying_count >= target_qualifying:
                            break

                _write_meta(meta_path, construct, qualifying_count, total_scanned, start_offset)
                logger.info(
                    f"[{construct}] scanned={total_scanned}, qualifying={qualifying_count}/{target_qualifying}, errors={errors}"
                )

            offset += len(texts)
            if len(texts) < batch_size:
                logger.warning(f"[{construct}] BigQuery exhausted at offset={offset}. Stopping.")
                break

    finally:
        csv_file.close()
        _write_meta(meta_path, construct, qualifying_count, total_scanned, start_offset)

    logger.info(
        f"[{construct}] DONE: {qualifying_count} qualifying from {total_scanned} scanned. "
        f"Resume offset: {start_offset + total_scanned}"
    )


async def screen_universal(
    output_dir: Path,
    criteria_dir: Path,
    *,
    fetch_fn,
    model_id: str = "gemini-2.5-flash",
    concurrency: int = 10,
    target_qualifying: int = 300,
    batch_size: int = 2000,
    start_offset: int = 0,
    cache: EvalCache | None = None,
    min_constructs: int = 5,
) -> None:
    """Screen texts that qualify for at least min_constructs constructs. Reuses cached results."""
    client = genai.Client()
    semaphore = asyncio.Semaphore(concurrency)
    cache = cache or EvalCache()
    all_constructs = list(CONSTRUCTS.keys())
    all_criteria = {c: load_criteria(c, docs_dir=criteria_dir) for c in all_constructs}

    csv_path = output_dir / "universal.csv"
    meta_path = output_dir / "universal_meta.txt"

    fieldnames = ["text", "constructs_matched"]
    for c in all_constructs:
        fieldnames.extend([f"{c}_level", f"{c}_reasoning"])

    existing_count = 0
    if start_offset == 0 and meta_path.exists():
        for line in meta_path.read_text().splitlines():
            if line.startswith("resume_offset:"):
                start_offset = int(line.split(":")[1].strip())
            elif line.startswith("qualifying:"):
                existing_count = int(line.split(":")[1].strip())
        if start_offset > 0:
            logger.info(f"[universal] Resuming from offset={start_offset}, {existing_count} already qualifying")

    qualifying_count = existing_count
    total_scanned = 0
    offset = start_offset
    cache_hits = 0

    if csv_path.exists() and existing_count > 0:
        csv_file = open(csv_path, "a", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    else:
        csv_file = open(csv_path, "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

    async def _evaluate_all_constructs(text: str) -> dict | None:
        nonlocal cache_hits
        tasks = [
            _call_gemini(client, semaphore, text, c, all_criteria[c], model_id, cache)
            for c in all_constructs
        ]
        results = await asyncio.gather(*tasks)

        row = {"text": text}
        matched = 0
        for construct, (_, result) in zip(all_constructs, results):
            if cache.get(text, construct) is not None:
                cache_hits += 1
            if result is not None and result["level"] > 0:
                matched += 1
                row[f"{construct}_level"] = result["level"]
                row[f"{construct}_reasoning"] = result["reasoning"]
            else:
                row[f"{construct}_level"] = 0
                row[f"{construct}_reasoning"] = ""

        if matched < min_constructs:
            return None
        row["constructs_matched"] = matched
        return row

    try:
        while qualifying_count < target_qualifying:
            rows = await fetch_fn(offset=offset, limit=batch_size)
            if not rows:
                logger.warning(f"[universal] BigQuery returned 0 rows at offset={offset}. Stopping.")
                break

            texts = [r["text"] for r in rows]
            logger.info(f"[universal] Fetched {len(texts)} rows (offset={offset})")

            for text in texts:
                if qualifying_count >= target_qualifying:
                    break
                total_scanned += 1
                row = await _evaluate_all_constructs(text)
                if row is not None:
                    writer.writerow(row)
                    csv_file.flush()
                    qualifying_count += 1

                if total_scanned % 50 == 0:
                    _write_meta(meta_path, "universal", qualifying_count, total_scanned, start_offset)
                    logger.info(
                        f"[universal] scanned={total_scanned}, qualifying={qualifying_count}/{target_qualifying}, cache_hits={cache_hits}"
                    )

            offset += len(texts)
            _write_meta(meta_path, "universal", qualifying_count, total_scanned, start_offset)

            if len(texts) < batch_size:
                logger.warning(f"[universal] BigQuery exhausted at offset={offset}. Stopping.")
                break

    finally:
        csv_file.close()
        _write_meta(meta_path, "universal", qualifying_count, total_scanned, start_offset)

    logger.info(
        f"[universal] DONE: {qualifying_count} qualifying from {total_scanned} scanned. "
        f"Cache hits: {cache_hits}. Resume offset: {start_offset + total_scanned}"
    )

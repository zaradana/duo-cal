"""Three-pass LLM pipeline for topic extraction."""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types

from src.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SentenceInput:
    item_id: str
    emotion: str
    sentence: str


@dataclass
class RawThemeResult:
    item_id: str
    emotion: str
    sentence: str
    raw_themes: list[str]


@dataclass
class TopicTaxonomy:
    canonical_topics: list[str]  # exactly 10
    raw_to_canonical: dict[str, str]

    def __post_init__(self):
        if len(self.canonical_topics) != 10:
            raise ValueError(
                f"Expected 10 canonical topics, got {len(self.canonical_topics)}"
            )


@dataclass
class TagResult:
    item_id: str
    emotion: str
    sentence: str
    topics: list[str]  # 1-3 canonical topics


# ---------------------------------------------------------------------------
# Task 2: Data Loading
# ---------------------------------------------------------------------------

def load_sentences(data_dir: Path) -> list[SentenceInput]:
    """Load sentences from data_dir.

    If data_dir itself contains reference.csv, treat it as a single emotion.
    Otherwise, scan subdirectories for reference.csv files.
    """
    sentences = []
    # Single emotion: data_dir/reference.csv exists
    if (data_dir / "reference.csv").exists():
        ref_paths = [data_dir / "reference.csv"]
    else:
        ref_paths = sorted(data_dir.glob("*/reference.csv"))

    for ref_path in ref_paths:
        emotion = ref_path.parent.name
        df = pd.read_csv(ref_path).dropna(subset=["sentences"])
        for _, row in df.iterrows():
            sentences.append(SentenceInput(item_id=row["item_id"], emotion=emotion, sentence=str(row["sentences"])))
        logger.info(f"Loaded {len(df)} sentences from {emotion}")
    logger.info(f"Loaded {len(sentences)} sentences across {len({s.emotion for s in sentences})} emotions")
    return sentences


# ---------------------------------------------------------------------------
# Task 3: Pass 1 — Open Theme Extraction
# ---------------------------------------------------------------------------

MODEL_ID = "gemini-2.5-flash"
MAX_CONCURRENCY = 10

PASS1_PROMPT = """Given the following sentence from an online support community, identify 1-3 short thematic labels that describe what the sentence is about. Return a JSON array of strings.

Sentence: "{sentence}"

Example output: ["family conflict", "emotional suppression"]"""


async def _call_gemini(client, prompt: str, max_output_tokens: int = 256) -> str:
    """Call Gemini API with JSON mode. No retry — callers handle retries."""
    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    response = await client.aio.models.generate_content(model=MODEL_ID, contents=prompt, config=config)
    return response.text


async def extract_raw_themes(sentences: list[SentenceInput], client) -> list[RawThemeResult]:
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    results: list[RawThemeResult] = []
    lock = asyncio.Lock()

    async def _process(s: SentenceInput):
        prompt = PASS1_PROMPT.format(sentence=s.sentence)
        for attempt in range(3):
            try:
                async with semaphore:
                    text = await _call_gemini(client, prompt)
                themes = json.loads(text)
                if isinstance(themes, list) and all(isinstance(t, str) for t in themes):
                    async with lock:
                        results.append(RawThemeResult(item_id=s.item_id, emotion=s.emotion, sentence=s.sentence, raw_themes=themes))
                    return
            except json.JSONDecodeError as e:
                logger.warning(f"Pass 1 attempt {attempt+1} failed for {s.item_id}: {e}")
        logger.warning(f"Skipping {s.item_id} after 3 failed attempts")

    await asyncio.gather(*[_process(s) for s in sentences])
    results.sort(key=lambda r: (r.emotion, r.item_id))
    logger.info(f"Pass 1 complete: {len(results)}/{len(sentences)} sentences tagged")
    return results


# ---------------------------------------------------------------------------
# Task 4: Pass 2 — Theme Consolidation
# ---------------------------------------------------------------------------

PASS2_REDUCE_PROMPT = """Below is a list of thematic labels extracted from sentences about emotions.
Group synonyms and near-synonyms, then return exactly {n_topics} canonical topic names that cover all these themes.

Raw themes:
{themes}

Return a JSON object with two keys:
- "canonical_topics": array of exactly {n_topics} topic name strings
- "raw_to_canonical": object mapping each raw theme to one canonical topic

Example:
{{
  "canonical_topics": ["social isolation", "family conflict", ...],
  "raw_to_canonical": {{"loneliness": "social isolation", "feeling alone": "social isolation", ...}}
}}"""

BATCH_SIZE = 100  # themes per batch in the reduce step


async def _reduce_batch(
    themes: list[str], n_topics: int, client
) -> dict[str, str]:
    """Reduce a batch of themes to n_topics, returning raw→canonical mapping."""
    prompt = PASS2_REDUCE_PROMPT.format(
        n_topics=n_topics, themes="\n".join(themes)
    )
    for attempt in range(3):
        text = await _call_gemini(client, prompt, max_output_tokens=4096)
        try:
            data = json.loads(text)
            mapping = data["raw_to_canonical"]
            if isinstance(mapping, dict) and len(data.get("canonical_topics", [])) == n_topics:
                return mapping
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Reduce batch attempt {attempt+1} failed: {e}")
    logger.warning(f"Reduce batch failed after 3 attempts, returning identity mapping")
    return {t: t for t in themes}


async def consolidate_themes(raw_themes: list[str], client) -> TopicTaxonomy:
    # Deduplicate case-insensitively
    seen = {}
    for t in raw_themes:
        key = t.lower().strip()
        if key not in seen:
            seen[key] = t
    unique_themes = list(seen.values())
    logger.info(f"Pass 2: {len(raw_themes)} raw themes -> {len(unique_themes)} unique")

    # Stage 1: reduce in batches of BATCH_SIZE → ~20 topics each
    if len(unique_themes) > BATCH_SIZE:
        batches = [
            unique_themes[i:i + BATCH_SIZE]
            for i in range(0, len(unique_themes), BATCH_SIZE)
        ]
        logger.info(f"Pass 2 stage 1: reducing {len(batches)} batches of ~{BATCH_SIZE} themes")
        all_mappings: dict[str, str] = {}
        for i, batch in enumerate(batches):
            n_topics = min(20, len(batch))
            mapping = await _reduce_batch(batch, n_topics, client)
            all_mappings.update(mapping)
            logger.info(f"  Batch {i+1}/{len(batches)}: {len(batch)} -> {len(set(mapping.values()))} topics")

        # Collect intermediate canonical topics
        intermediate_topics = list(set(all_mappings.values()))
        logger.info(f"Pass 2 stage 1 complete: {len(intermediate_topics)} intermediate topics")
    else:
        intermediate_topics = unique_themes
        all_mappings = {t: t for t in unique_themes}

    # Stage 2: final merge to exactly 10
    final_mapping = await _reduce_batch(intermediate_topics, 10, client)
    canonical_topics = sorted(set(final_mapping.values()))

    if len(canonical_topics) != 10:
        raise ValueError(f"Expected 10 canonical topics after final merge, got {len(canonical_topics)}")

    # Build full raw→canonical mapping by chaining stage 1 → stage 2
    raw_to_canonical = {}
    for raw_theme, intermediate in all_mappings.items():
        raw_to_canonical[raw_theme] = final_mapping.get(intermediate, canonical_topics[0])

    taxonomy = TopicTaxonomy(
        canonical_topics=canonical_topics,
        raw_to_canonical=raw_to_canonical,
    )
    logger.info(f"Pass 2 complete: {taxonomy.canonical_topics}")
    return taxonomy


# ---------------------------------------------------------------------------
# Task 5: Pass 3 — Constrained Tagging with OOV Validation
# ---------------------------------------------------------------------------

PASS3_PROMPT = """Assign 1-3 topics to the following sentence. You MUST select only from this list:
{topics}

Sentence: "{sentence}"

Return a JSON array of 1-3 topic strings from the list above."""


def _validate_topics(raw_topics: list[str], taxonomy: TopicTaxonomy) -> list[str]:
    valid = set(taxonomy.canonical_topics)
    return [t for t in raw_topics if t in valid]


async def tag_sentences(sentences: list[SentenceInput], taxonomy: TopicTaxonomy, client) -> list[TagResult]:
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    results: list[TagResult] = []
    lock = asyncio.Lock()
    topics_json = json.dumps(taxonomy.canonical_topics)

    async def _process(s: SentenceInput):
        prompt = PASS3_PROMPT.format(topics=topics_json, sentence=s.sentence)
        for attempt in range(2):
            try:
                async with semaphore:
                    text = await _call_gemini(client, prompt)
                raw_topics = json.loads(text)
                if not isinstance(raw_topics, list):
                    logger.warning(f"Pass 3 non-list response for {s.item_id}, attempt {attempt+1}")
                    continue
                valid = _validate_topics(raw_topics, taxonomy)
                if valid:
                    async with lock:
                        results.append(TagResult(item_id=s.item_id, emotion=s.emotion, sentence=s.sentence, topics=valid))
                    return
                logger.warning(f"All OOV for {s.item_id}, attempt {attempt+1}")
            except json.JSONDecodeError as e:
                logger.warning(f"Pass 3 attempt {attempt+1} failed for {s.item_id}: {e}")
        logger.warning(f"Falling back to {taxonomy.canonical_topics[0]} for {s.item_id}")
        async with lock:
            results.append(TagResult(item_id=s.item_id, emotion=s.emotion, sentence=s.sentence, topics=[taxonomy.canonical_topics[0]]))

    await asyncio.gather(*[_process(s) for s in sentences])
    results.sort(key=lambda r: (r.emotion, r.item_id))
    logger.info(f"Pass 3 complete: {len(results)} sentences tagged")
    return results


# ---------------------------------------------------------------------------
# Task 6: Save/Load Helpers
# ---------------------------------------------------------------------------

def save_pass1_results(results: list[RawThemeResult], path: Path) -> None:
    data = [{"item_id": r.item_id, "emotion": r.emotion, "sentence": r.sentence, "raw_themes": r.raw_themes} for r in results]
    path.write_text(json.dumps(data, indent=2))
    logger.info(f"Saved pass 1 results to {path}")


def load_pass1_results(path: Path) -> list[RawThemeResult]:
    data = json.loads(path.read_text())
    return [RawThemeResult(**item) for item in data]


def save_taxonomy(taxonomy: TopicTaxonomy, path: Path) -> None:
    data = {"canonical_topics": taxonomy.canonical_topics, "raw_to_canonical": taxonomy.raw_to_canonical}
    path.write_text(json.dumps(data, indent=2))
    logger.info(f"Saved taxonomy to {path}")


def load_taxonomy(path: Path) -> TopicTaxonomy:
    data = json.loads(path.read_text())
    return TopicTaxonomy(**data)


def save_topics_csv(results: list[TagResult], path: Path) -> None:
    rows = [{"item_id": r.item_id, "sentences": r.sentence, "topics": ";".join(r.topics)} for r in results]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    logger.info(f"Saved topics CSV to {path}")


# ---------------------------------------------------------------------------
# Task 7: Orchestrator
# ---------------------------------------------------------------------------

async def run_topic_extraction(data_dir: Path) -> None:
    """Run the three-pass topic extraction pipeline."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY environment variable is required")

    client = genai.Client(api_key=api_key)

    pass1_path = data_dir / "topic_pass1_raw.json"
    taxonomy_path = data_dir / "topic_taxonomy.json"

    # Pass 1
    if pass1_path.exists():
        logger.info(f"Loading existing pass 1 results from {pass1_path}")
        pass1_results = load_pass1_results(pass1_path)
    else:
        sentences = load_sentences(data_dir)
        pass1_results = await extract_raw_themes(sentences, client)
        save_pass1_results(pass1_results, pass1_path)

    if not pass1_results:
        raise RuntimeError("Pass 1 produced no results — check that reference.csv files exist")

    # Pass 2
    if taxonomy_path.exists():
        logger.info(f"Loading existing taxonomy from {taxonomy_path}")
        taxonomy = load_taxonomy(taxonomy_path)
    else:
        all_raw = []
        for r in pass1_results:
            all_raw.extend(r.raw_themes)
        taxonomy = await consolidate_themes(all_raw, client)
        save_taxonomy(taxonomy, taxonomy_path)

    # Pass 3 (per-emotion resumability)
    single_emotion = (data_dir / "reference.csv").exists()
    emotions: dict[str, list[SentenceInput]] = {}
    for r in pass1_results:
        emotions.setdefault(r.emotion, []).append(
            SentenceInput(item_id=r.item_id, emotion=r.emotion, sentence=r.sentence)
        )

    for emotion, emotion_sentences in sorted(emotions.items()):
        emotion_dir = data_dir if single_emotion else data_dir / emotion
        topics_csv_path = emotion_dir / "topics.csv"
        if topics_csv_path.exists():
            logger.info(f"Skipping {emotion}: topics.csv already exists")
            continue
        tag_results = await tag_sentences(emotion_sentences, taxonomy, client)
        save_topics_csv(tag_results, topics_csv_path)

    logger.info("Topic extraction complete")

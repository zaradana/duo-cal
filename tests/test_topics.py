import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch as mock_patch

import pandas as pd
import pytest

from src.topics.extraction import (
    SentenceInput,
    RawThemeResult,
    TopicTaxonomy,
    TagResult,
    load_sentences,
    extract_raw_themes,
    consolidate_themes,
    tag_sentences,
    save_pass1_results,
    load_pass1_results,
    save_taxonomy,
    load_taxonomy,
    save_topics_csv,
    run_topic_extraction,
)
from src.cli.topics import cmd_topic_extract


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_client(responses):
    """Create a mock genai.Client.

    responses: dict[str,str] for concurrent-safe lookup, or list[str] for sequential.
    """
    client = MagicMock()
    if isinstance(responses, dict):
        def _lookup(*args, **kwargs):
            prompt = args[1] if len(args) > 1 else kwargs.get("contents", "")
            for key, value in responses.items():
                if key in prompt:
                    return MagicMock(text=value)
            raise ValueError(f"No mock response for prompt: {prompt[:80]}")
        client.aio.models.generate_content = AsyncMock(side_effect=_lookup)
    else:
        client.aio.models.generate_content = AsyncMock(
            side_effect=[MagicMock(text=r) for r in responses]
        )
    return client


def _make_taxonomy():
    return TopicTaxonomy(
        canonical_topics=[f"topic_{i}" for i in range(10)],
        raw_to_canonical={},
    )


# ---------------------------------------------------------------------------
# Task 1: Data Types
# ---------------------------------------------------------------------------

def test_sentence_input():
    s = SentenceInput(item_id="item_001", emotion="sadness", sentence="I feel sad")
    assert s.item_id == "item_001"
    assert s.emotion == "sadness"


def test_topic_taxonomy_valid():
    topics = [f"topic_{i}" for i in range(10)]
    mapping = {"raw_a": "topic_0", "raw_b": "topic_1"}
    t = TopicTaxonomy(canonical_topics=topics, raw_to_canonical=mapping)
    assert len(t.canonical_topics) == 10


def test_topic_taxonomy_rejects_wrong_count():
    with pytest.raises(ValueError, match="Expected 10"):
        TopicTaxonomy(canonical_topics=["a", "b", "c"], raw_to_canonical={})


def test_topic_taxonomy_rejects_20():
    with pytest.raises(ValueError, match="Expected 10"):
        TopicTaxonomy(canonical_topics=[f"t{i}" for i in range(20)], raw_to_canonical={})


def test_raw_theme_result():
    r = RawThemeResult(item_id="item_001", emotion="sadness", sentence="test", raw_themes=["a", "b"])
    assert len(r.raw_themes) == 2


def test_tag_result():
    t = TagResult(item_id="item_001", emotion="sadness", sentence="test", topics=["a"])
    assert t.topics == ["a"]


# ---------------------------------------------------------------------------
# Task 2: Data Loading
# ---------------------------------------------------------------------------

def test_load_sentences():
    sentences = load_sentences(data_dir=Path("data"))
    assert len(sentences) > 1000
    assert all(isinstance(s, SentenceInput) for s in sentences)
    emotions = {s.emotion for s in sentences}
    assert "sadness" in emotions
    assert "anger" in emotions


def test_load_sentences_has_item_ids():
    sentences = load_sentences(data_dir=Path("data"))
    assert all(s.item_id.startswith("item_") for s in sentences)
    assert all(len(s.sentence) > 0 for s in sentences)


def test_load_sentences_single_emotion():
    """Can target a single emotion directory."""
    sentences = load_sentences(data_dir=Path("data/sadness"))
    assert len(sentences) > 0
    assert all(s.emotion == "sadness" for s in sentences)


# ---------------------------------------------------------------------------
# Task 3: Pass 1 — Open Theme Extraction
# ---------------------------------------------------------------------------

def test_extract_raw_themes():
    sentences = [
        SentenceInput("item_001", "sadness", "I feel alone"),
        SentenceInput("item_002", "sadness", "My family doesn't understand"),
    ]
    responses = {
        "I feel alone": json.dumps(["isolation", "loneliness"]),
        "My family doesn't understand": json.dumps(["family conflict", "communication"]),
    }
    client = _make_mock_client(responses)
    results = asyncio.run(extract_raw_themes(sentences, client))
    assert len(results) == 2
    by_id = {r.item_id: r for r in results}
    assert by_id["item_001"].raw_themes == ["isolation", "loneliness"]
    assert by_id["item_002"].raw_themes == ["family conflict", "communication"]


def test_extract_raw_themes_skips_invalid_json():
    sentences = [SentenceInput("item_001", "sadness", "I feel alone")]
    client = _make_mock_client({"I feel alone": "not valid json"})
    results = asyncio.run(extract_raw_themes(sentences, client))
    assert len(results) == 0


# ---------------------------------------------------------------------------
# Task 4: Pass 2 — Theme Consolidation
# ---------------------------------------------------------------------------

def test_consolidate_themes():
    """Small list (<BATCH_SIZE) goes directly to final merge."""
    raw_themes = [
        "isolation", "loneliness", "feeling alone", "family conflict",
        "self-worth", "coping", "grief", "work stress",
        "communication", "anger", "therapy", "relationships",
    ]
    canonical = sorted([f"topic_{i}" for i in range(10)])
    mapping = {t: f"topic_{i % 10}" for i, t in enumerate(raw_themes)}
    response = json.dumps({"canonical_topics": canonical, "raw_to_canonical": mapping})
    client = _make_mock_client([response])
    taxonomy = asyncio.run(consolidate_themes(raw_themes, client))
    assert len(taxonomy.canonical_topics) == 10
    assert all(t in taxonomy.raw_to_canonical for t in raw_themes)


def test_consolidate_themes_retries_wrong_count():
    """_reduce_batch retries when model returns wrong topic count."""
    bad_response = json.dumps({"canonical_topics": ["a", "b", "c"], "raw_to_canonical": {"x": "a"}})
    good_topics = sorted([f"topic_{i}" for i in range(10)])
    # Need all 10 unique values in the mapping for sorted(set(values)) to give 10
    good_mapping = {f"topic_{i}": f"topic_{i}" for i in range(10)}
    good_mapping["x"] = "topic_0"
    good_response = json.dumps({"canonical_topics": good_topics, "raw_to_canonical": good_mapping})
    client = _make_mock_client([bad_response, good_response])
    taxonomy = asyncio.run(consolidate_themes(["x"], client))
    assert len(taxonomy.canonical_topics) == 10


def test_consolidate_themes_raises_after_retries():
    """Raises ValueError when _reduce_batch fails all attempts and identity fallback gives wrong count."""
    # With a single theme "x", identity fallback maps "x"->"x", giving 1 canonical topic, not 10
    bad = json.dumps({"canonical_topics": ["a"], "raw_to_canonical": {}})
    client = _make_mock_client([bad, bad, bad])
    with pytest.raises(ValueError, match="Expected 10"):
        asyncio.run(consolidate_themes(["x"], client))


def test_consolidate_themes_batched():
    """Large list (>BATCH_SIZE) triggers two-stage consolidation."""
    from src.topics.extraction import BATCH_SIZE

    # Create 150 unique themes (> BATCH_SIZE of 100)
    raw_themes = [f"theme_{i}" for i in range(150)]

    # Stage 1: two batches, each reduced to 20 topics
    batch1_topics = [f"intermediate_{i}" for i in range(20)]
    batch1_mapping = {f"theme_{i}": f"intermediate_{i % 20}" for i in range(100)}
    batch1_response = json.dumps({"canonical_topics": batch1_topics, "raw_to_canonical": batch1_mapping})

    batch2_topics = [f"intermediate_{i}" for i in range(20)]
    batch2_mapping = {f"theme_{i}": f"intermediate_{i % 20}" for i in range(100, 150)}
    batch2_response = json.dumps({"canonical_topics": batch2_topics, "raw_to_canonical": batch2_mapping})

    # Stage 2: merge ~20 intermediate topics → 10 final
    final_topics = sorted([f"final_{i}" for i in range(10)])
    final_mapping = {f"intermediate_{i}": f"final_{i % 10}" for i in range(20)}
    final_response = json.dumps({"canonical_topics": final_topics, "raw_to_canonical": final_mapping})

    client = _make_mock_client([batch1_response, batch2_response, final_response])
    taxonomy = asyncio.run(consolidate_themes(raw_themes, client))

    assert len(taxonomy.canonical_topics) == 10
    # Every raw theme should map to a final canonical topic
    assert len(taxonomy.raw_to_canonical) == 150
    assert all(v.startswith("final_") for v in taxonomy.raw_to_canonical.values())


# ---------------------------------------------------------------------------
# Task 5: Pass 3 — Constrained Tagging with OOV Validation
# ---------------------------------------------------------------------------

def test_tag_sentences():
    sentences = [SentenceInput("item_001", "sadness", "I feel alone")]
    taxonomy = _make_taxonomy()
    responses = {"I feel alone": json.dumps(["topic_0", "topic_3"])}
    client = _make_mock_client(responses)
    results = asyncio.run(tag_sentences(sentences, taxonomy, client))
    assert len(results) == 1
    assert results[0].topics == ["topic_0", "topic_3"]


def test_tag_sentences_drops_oov_labels():
    sentences = [SentenceInput("item_001", "sadness", "test sentence here")]
    taxonomy = _make_taxonomy()
    responses = {"test sentence here": json.dumps(["topic_0", "HALLUCINATED_TOPIC", "topic_2"])}
    client = _make_mock_client(responses)
    results = asyncio.run(tag_sentences(sentences, taxonomy, client))
    assert results[0].topics == ["topic_0", "topic_2"]


def test_tag_sentences_fallback_when_all_oov():
    sentences = [SentenceInput("item_001", "sadness", "test fallback sentence")]
    taxonomy = _make_taxonomy()
    responses = {"test fallback sentence": json.dumps(["bad_1", "bad_2"])}
    client = _make_mock_client(responses)
    results = asyncio.run(tag_sentences(sentences, taxonomy, client))
    assert results[0].topics == ["topic_0"]


# ---------------------------------------------------------------------------
# Task 6: Save/Load Helpers
# ---------------------------------------------------------------------------

def test_save_load_pass1_results(tmp_path):
    results = [
        RawThemeResult("item_001", "sadness", "test sentence", ["a", "b"]),
        RawThemeResult("item_002", "anger", "another", ["c"]),
    ]
    path = tmp_path / "pass1.json"
    save_pass1_results(results, path)
    loaded = load_pass1_results(path)
    assert len(loaded) == 2
    assert loaded[0].raw_themes == ["a", "b"]


def test_save_load_taxonomy(tmp_path):
    taxonomy = TopicTaxonomy(
        canonical_topics=[f"topic_{i}" for i in range(10)],
        raw_to_canonical={"raw_a": "topic_0"},
    )
    path = tmp_path / "taxonomy.json"
    save_taxonomy(taxonomy, path)
    loaded = load_taxonomy(path)
    assert len(loaded.canonical_topics) == 10
    assert loaded.raw_to_canonical["raw_a"] == "topic_0"


def test_save_load_topics_csv(tmp_path):
    results = [
        TagResult("item_001", "sadness", "test", ["topic_0", "topic_1"]),
        TagResult("item_002", "sadness", "other", ["topic_3"]),
    ]
    path = tmp_path / "topics.csv"
    save_topics_csv(results, path)
    df = pd.read_csv(path)
    assert list(df.columns) == ["item_id", "sentences", "topics"]
    assert df.iloc[0]["topics"] == "topic_0;topic_1"
    assert df.iloc[1]["topics"] == "topic_3"


# ---------------------------------------------------------------------------
# Task 7: Orchestrator
# ---------------------------------------------------------------------------

def test_run_topic_extraction_full_pipeline(tmp_path):
    """Integration test: three-pass pipeline with mocked Gemini responses."""
    emotion_dir = tmp_path / "data" / "test_emotion"
    emotion_dir.mkdir(parents=True)
    ref_df = pd.DataFrame({
        "item_id": ["item_001", "item_002"],
        "sentences": ["I feel alone", "My family argues"],
    })
    ref_df.to_csv(emotion_dir / "reference.csv", index=False)


    canonical = sorted([f"topic_{i}" for i in range(10)])
    # The mapping must contain all 10 canonical topics as values
    # so sorted(set(values)) yields exactly 10
    pass2_mapping = {f"topic_{i}": f"topic_{i}" for i in range(10)}
    pass2_mapping.update({
        "isolation": "topic_0",
        "loneliness": "topic_0",
        "family conflict": "topic_1",
    })
    pass2_response = json.dumps({
        "canonical_topics": canonical,
        "raw_to_canonical": pass2_mapping,
    })

    def _smart_response(*args, **kwargs):
        prompt = args[1] if len(args) > 1 else kwargs.get("contents", "")
        if "I feel alone" in prompt and "topic_" not in prompt:
            return MagicMock(text=json.dumps(["isolation", "loneliness"]))
        if "My family argues" in prompt and "topic_" not in prompt:
            return MagicMock(text=json.dumps(["family conflict"]))
        if "return exactly" in prompt and "canonical topic" in prompt:
            return MagicMock(text=pass2_response)
        if "I feel alone" in prompt and "topic_" in prompt:
            return MagicMock(text=json.dumps(["topic_0"]))
        if "My family argues" in prompt and "topic_" in prompt:
            return MagicMock(text=json.dumps(["topic_1"]))
        raise ValueError(f"Unexpected prompt: {prompt[:80]}")

    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(side_effect=_smart_response)

    with mock_patch("src.topics.extraction.genai") as mock_genai, \
         mock_patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
        mock_genai.Client.return_value = mock_client
        asyncio.run(run_topic_extraction(data_dir=tmp_path / "data"))

    taxonomy_path = tmp_path / "data" / "topic_taxonomy.json"
    assert taxonomy_path.exists()
    taxonomy = json.loads(taxonomy_path.read_text())
    assert len(taxonomy["canonical_topics"]) == 10

    topics_path = emotion_dir / "topics.csv"
    assert topics_path.exists()
    df = pd.read_csv(topics_path)
    assert len(df) == 2
    assert "topics" in df.columns


def test_run_topic_extraction_resumes_from_pass1(tmp_path):
    """If pass1 results exist, skip pass1 and go to pass2."""
    emotion_dir = tmp_path / "data" / "test_emotion"
    emotion_dir.mkdir(parents=True)
    ref_df = pd.DataFrame({"item_id": ["item_001"], "sentences": ["I feel alone"]})
    ref_df.to_csv(emotion_dir / "reference.csv", index=False)


    pass1_path = tmp_path / "data" / "topic_pass1_raw.json"
    pass1_data = [{
        "item_id": "item_001",
        "emotion": "test_emotion",
        "sentence": "I feel alone",
        "raw_themes": ["isolation"],
    }]
    pass1_path.write_text(json.dumps(pass1_data))

    canonical = sorted([f"topic_{i}" for i in range(10)])
    pass2_mapping = {f"topic_{i}": f"topic_{i}" for i in range(10)}
    pass2_mapping["isolation"] = "topic_0"
    pass2_response = json.dumps({
        "canonical_topics": canonical,
        "raw_to_canonical": pass2_mapping,
    })

    def _smart_response(*args, **kwargs):
        prompt = args[1] if len(args) > 1 else kwargs.get("contents", "")
        if "return exactly" in prompt and "canonical topic" in prompt:
            return MagicMock(text=pass2_response)
        if "I feel alone" in prompt:
            return MagicMock(text=json.dumps(["topic_0"]))
        raise ValueError(f"Unexpected prompt: {prompt[:80]}")

    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(side_effect=_smart_response)

    with mock_patch("src.topics.extraction.genai") as mock_genai, \
         mock_patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
        mock_genai.Client.return_value = mock_client
        asyncio.run(run_topic_extraction(data_dir=tmp_path / "data"))

    assert (emotion_dir / "topics.csv").exists()


# ---------------------------------------------------------------------------
# Task 8: CLI Command
# ---------------------------------------------------------------------------

def test_cmd_topic_extract_arg_parsing():
    from src.cli.main import main

    with mock_patch("sys.argv", ["main", "topic-extract", "--data-dir", "data/sadness"]):
        with mock_patch("src.cli.main.cmd_topic_extract") as mock_cmd:
            main()
            assert mock_cmd.called, "topic-extract command was not routed"
            args = mock_cmd.call_args[0][0]
            assert args.data_dir == "data/sadness"


def test_cmd_topic_extract_default_data_dir():
    from src.cli.main import main

    with mock_patch("sys.argv", ["main", "topic-extract"]):
        with mock_patch("src.cli.main.cmd_topic_extract") as mock_cmd:
            main()
            assert mock_cmd.called
            assert mock_cmd.call_args[0][0].data_dir == "data"

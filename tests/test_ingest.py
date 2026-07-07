# tests/test_ingest.py
"""TDD tests for the data ingestion layer."""
import csv
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# 1. EmotionConfig new fields
# ---------------------------------------------------------------------------

def test_emotion_config_new_fields_optional():
    """Existing configs parse without sample_size/source/source_category."""
    from src.data.schemas import EmotionConfig
    cfg = EmotionConfig(label_min=1, label_max=10, experts=["expert1"])
    assert cfg.sample_size is None
    assert cfg.source is None
    assert cfg.source_category is None


def test_emotion_config_source_category_rejects_non_amazon():
    """source_category set on non-Amazon source raises ValueError."""
    from src.data.schemas import EmotionConfig
    with pytest.raises(ValueError, match="source_category"):
        EmotionConfig(
            label_min=1, label_max=5,
            source="yelp", source_category="Books",
        )


def test_emotion_config_source_category_allowed_for_amazon():
    """source_category is valid when source='amazon'."""
    from src.data.schemas import EmotionConfig
    cfg = EmotionConfig(
        label_min=1, label_max=5,
        source="amazon", source_category="Books",
    )
    assert cfg.source_category == "Books"


# ---------------------------------------------------------------------------
# 2. Label mapping
# ---------------------------------------------------------------------------

def test_map_label_yelp():
    from src.data.ingest import _map_label
    assert _map_label("yelp", 0) == 1
    assert _map_label("yelp", 4) == 5


def test_map_label_amazon():
    from src.data.ingest import _map_label
    assert _map_label("amazon", 0) == 1
    assert _map_label("amazon", 4) == 5
    assert _map_label("amazon", 2) == 3


def test_map_label_onestop():
    from src.data.ingest import _map_label
    # 0=Adv→3, 1=Int→2, 2=Ele→1
    assert _map_label("onestop", 0) == 3
    assert _map_label("onestop", 1) == 2
    assert _map_label("onestop", 2) == 1


def test_map_label_invalid_source():
    from src.data.ingest import _map_label
    with pytest.raises(ValueError, match="Unknown source"):
        _map_label("nonexistent", 1)


# ---------------------------------------------------------------------------
# 3. Balanced sampling
# ---------------------------------------------------------------------------

def test_sample_balanced_correct_count():
    """N=15 with 5 labels gives exactly 3 per label."""
    from src.data.ingest import _sample_balanced
    texts = [f"text_{i}" for i in range(50)]
    labels = [i % 5 for i in range(50)]  # 10 of each label 0-4
    sampled_texts, sampled_labels = _sample_balanced(texts, labels, n=15, seed=42)
    assert len(sampled_texts) == 15
    assert len(sampled_labels) == 15
    from collections import Counter
    counts = Counter(sampled_labels)
    assert all(c == 3 for c in counts.values())


def test_sample_balanced_remainder():
    """N=17 with 5 labels: total=17, no duplicates."""
    from src.data.ingest import _sample_balanced
    texts = [f"text_{i}" for i in range(50)]
    labels = [i % 5 for i in range(50)]
    sampled_texts, sampled_labels = _sample_balanced(texts, labels, n=17, seed=42)
    assert len(sampled_texts) == 17
    assert len(set(sampled_texts)) == 17  # no duplicates


def test_sample_balanced_no_duplicates():
    """Large sample still has no duplicates."""
    from src.data.ingest import _sample_balanced
    texts = [f"text_{i}" for i in range(100)]
    labels = [i % 3 for i in range(100)]
    sampled_texts, sampled_labels = _sample_balanced(texts, labels, n=90, seed=7)
    assert len(sampled_texts) == 90
    assert len(set(sampled_texts)) == 90


def test_sample_balanced_exceeds_dataset():
    """N > len(dataset) returns all items."""
    from src.data.ingest import _sample_balanced
    texts = [f"text_{i}" for i in range(10)]
    labels = [i % 2 for i in range(10)]
    sampled_texts, sampled_labels = _sample_balanced(texts, labels, n=1000, seed=42)
    assert len(sampled_texts) == 10


def test_sample_balanced_deterministic():
    """Same seed produces same output."""
    from src.data.ingest import _sample_balanced
    texts = [f"text_{i}" for i in range(50)]
    labels = [i % 5 for i in range(50)]
    a = _sample_balanced(texts, labels, n=10, seed=99)
    b = _sample_balanced(texts, labels, n=10, seed=99)
    assert a == b


# ---------------------------------------------------------------------------
# 4. CSV writing
# ---------------------------------------------------------------------------

def test_write_csvs_creates_files(tmp_path):
    """Writes reference.csv and expert1.csv."""
    from src.data.ingest import _write_csvs
    items = [
        {"item_id": "item_001", "sentences": "Hello world", "score": 3},
        {"item_id": "item_002", "sentences": "Goodbye world", "score": 5},
    ]
    _write_csvs(items, tmp_path)
    assert (tmp_path / "reference.csv").exists()
    assert (tmp_path / "expert1.csv").exists()


def test_write_csvs_content(tmp_path):
    """CSV content matches input with correct column names."""
    from src.data.ingest import _write_csvs
    items = [
        {"item_id": "item_001", "sentences": "Hello world", "score": 3},
        {"item_id": "item_002", "sentences": "Goodbye world", "score": 5},
    ]
    _write_csvs(items, tmp_path)

    # reference.csv has item_id + sentences (no score)
    with open(tmp_path / "reference.csv") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert rows[0]["item_id"] == "item_001"
    assert rows[0]["sentences"] == "Hello world"
    assert "score" not in rows[0]

    # expert1.csv has item_id + sentences + score
    with open(tmp_path / "expert1.csv") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert rows[1]["score"] == "5"
    assert rows[1]["sentences"] == "Goodbye world"


# ---------------------------------------------------------------------------
# 5. Ingest orchestration
# ---------------------------------------------------------------------------

def test_ingest_rejects_no_source(tmp_path):
    """ValueError when emotion has no source field."""
    from src.data.ingest import ingest_dataset
    from src.data.schemas import EmotionConfig
    cfg = EmotionConfig(label_min=1, label_max=5, experts=["expert1"])
    with pytest.raises(ValueError, match="source"):
        ingest_dataset("test_emotion", cfg, tmp_path)


def test_ingest_skips_existing(tmp_path):
    """Silently returns when reference.csv already exists and force=False."""
    from src.data.ingest import ingest_dataset
    from src.data.schemas import EmotionConfig
    out_dir = tmp_path / "yelp"
    out_dir.mkdir()
    (out_dir / "reference.csv").write_text("item_id,sentences\n")
    cfg = EmotionConfig(
        label_min=1, label_max=5, source="yelp",
        experts=["expert1"],
    )
    result = ingest_dataset("yelp", cfg, tmp_path, force=False)
    assert result == out_dir


# ---------------------------------------------------------------------------
# 6. source_path field on EmotionConfig
# ---------------------------------------------------------------------------

def test_source_path_field_is_optional():
    """EmotionConfig parses without source_path."""
    from src.data.schemas import EmotionConfig
    cfg = EmotionConfig(label_min=1, label_max=10, experts=["expert1"])
    assert cfg.source_path is None


def test_source_path_field_accepts_value():
    """EmotionConfig accepts a string source_path."""
    from src.data.schemas import EmotionConfig
    cfg = EmotionConfig(label_min=1, label_max=10, source_path="/data/asap/training_set_rel3.tsv")
    assert cfg.source_path == "/data/asap/training_set_rel3.tsv"


# ---------------------------------------------------------------------------
# 7. ASAP scale constants and normalization
# ---------------------------------------------------------------------------

def test_asap_scale_constants():
    """All 8 ASAP essay sets have correct (raw_min, raw_max) tuples."""
    from src.data.ingest import _ASAP_SCALE
    assert _ASAP_SCALE[1] == (1, 6)
    assert _ASAP_SCALE[2] == (1, 6)
    assert _ASAP_SCALE[3] == (0, 3)
    assert _ASAP_SCALE[4] == (0, 3)
    assert _ASAP_SCALE[5] == (0, 4)
    assert _ASAP_SCALE[6] == (0, 4)
    assert _ASAP_SCALE[7] == (0, 15)
    assert _ASAP_SCALE[8] == (0, 60)
    assert len(_ASAP_SCALE) == 8


def test_normalize_asap_score_set1():
    """Set 1: per-rater range 1-6, raw_min=1, so raw 1→1 and raw 6→6."""
    from src.data.ingest import _normalize_asap_score
    raw_min, _ = (1, 6)
    assert _normalize_asap_score(1, raw_min) == 1
    assert _normalize_asap_score(6, raw_min) == 6


def test_normalize_asap_score_set3():
    """Set 3: raw_min=0, so raw 0→1 and raw 3→4."""
    from src.data.ingest import _normalize_asap_score
    raw_min, _ = (0, 3)
    assert _normalize_asap_score(0, raw_min) == 1
    assert _normalize_asap_score(3, raw_min) == 4


# ---------------------------------------------------------------------------
# 8. _load_asap
# ---------------------------------------------------------------------------

def _make_asap_tsv(tmp_path: Path) -> Path:
    """Create a minimal ASAP-format TSV with rows from two essay sets."""
    tsv_path = tmp_path / "training_set_rel3.tsv"
    # Columns: essay_id, essay_set, essay, rater1_domain1, rater2_domain1, domain1_score, extra_col
    rows = [
        ["essay_id", "essay_set", "essay", "rater1_domain1", "rater2_domain1", "domain1_score", "extra"],
        # Set 3 rows (raw_min=0)
        ["1", "3", "Essay about dogs", "2", "3", "2", "ignore"],
        ["2", "3", "Essay about cats", "1", "1", "1", "ignore"],
        ["3", "3", "Essay about birds", "0", "2", "1", "ignore"],
        # Set 4 rows (different set - should be filtered out)
        ["4", "4", "Essay about trees", "3", "2", "3", "ignore"],
        ["5", "4", "Essay about rivers", "0", "1", "0", "ignore"],
    ]
    with open(tsv_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(rows)
    return tsv_path


def test_load_asap_filters_by_set(tmp_path):
    """Only rows matching the requested essay_set are returned."""
    from src.data.ingest import _load_asap
    tsv_path = _make_asap_tsv(tmp_path)
    texts, rater1_scores, rater2_scores = _load_asap(tsv_path, essay_set=3)
    assert len(texts) == 3
    assert len(rater1_scores) == 3
    assert len(rater2_scores) == 3
    assert "Essay about dogs" in texts
    assert "Essay about cats" in texts
    assert "Essay about birds" in texts
    # Set 4 rows excluded
    assert "Essay about trees" not in texts


def test_load_asap_normalizes_scores(tmp_path):
    """Scores are normalized: raw 0 → 1, raw 2 → 3 (for set 3, raw_min=0)."""
    from src.data.ingest import _load_asap
    tsv_path = _make_asap_tsv(tmp_path)
    texts, rater1_scores, rater2_scores = _load_asap(tsv_path, essay_set=3)
    # Row 1: rater1=2 → 2-0+1=3, rater2=3 → 3-0+1=4
    # Row 2: rater1=1 → 2, rater2=1 → 2
    # Row 3: rater1=0 → 1, rater2=2 → 3
    idx = texts.index("Essay about dogs")
    assert rater1_scores[idx] == 3
    assert rater2_scores[idx] == 4

    idx = texts.index("Essay about birds")
    assert rater1_scores[idx] == 1
    assert rater2_scores[idx] == 3


def test_load_asap_missing_file(tmp_path):
    """FileNotFoundError with Kaggle instructions if TSV doesn't exist."""
    from src.data.ingest import _load_asap
    missing = tmp_path / "nonexistent.tsv"
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        _load_asap(missing, essay_set=3)


# ---------------------------------------------------------------------------
# 9. _write_multi_rater_csvs
# ---------------------------------------------------------------------------

def test_write_multi_rater_csvs_creates_files(tmp_path):
    """Creates reference.csv and one CSV per rater."""
    from src.data.ingest import _write_multi_rater_csvs
    items = [
        {"item_id": "item_001", "sentences": "Hello", "rater1": 3, "rater2": 4},
        {"item_id": "item_002", "sentences": "World", "rater1": 2, "rater2": 2},
    ]
    _write_multi_rater_csvs(items, tmp_path)
    assert (tmp_path / "reference.csv").exists()
    assert (tmp_path / "rater1.csv").exists()
    assert (tmp_path / "rater2.csv").exists()


def test_write_multi_rater_csvs_content(tmp_path):
    """reference.csv has item_id+sentences; rater CSVs have item_id+sentences+score."""
    from src.data.ingest import _write_multi_rater_csvs
    items = [
        {"item_id": "item_001", "sentences": "Hello", "rater1": 3, "rater2": 4},
        {"item_id": "item_002", "sentences": "World", "rater1": 2, "rater2": 2},
    ]
    _write_multi_rater_csvs(items, tmp_path)

    # reference.csv: only item_id and sentences
    with open(tmp_path / "reference.csv") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["item_id"] == "item_001"
    assert rows[0]["sentences"] == "Hello"
    assert "score" not in rows[0]
    assert "rater1" not in rows[0]

    # rater1.csv: item_id, sentences, score
    with open(tmp_path / "rater1.csv") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["score"] == "3"
    assert rows[1]["score"] == "2"
    assert rows[0]["sentences"] == "Hello"

    # rater2.csv: correct scores
    with open(tmp_path / "rater2.csv") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert rows[0]["score"] == "4"
    assert rows[1]["score"] == "2"


def test_write_multi_rater_csvs_no_extra_rater_files(tmp_path):
    """Only rater CSVs for detected rater keys, no extra files."""
    from src.data.ingest import _write_multi_rater_csvs
    items = [
        {"item_id": "item_001", "sentences": "Text", "annotator_a": 5},
    ]
    _write_multi_rater_csvs(items, tmp_path)
    assert (tmp_path / "annotator_a.csv").exists()
    # reference.csv and annotator_a.csv only (no rater1.csv, rater2.csv)
    assert not (tmp_path / "rater1.csv").exists()
    assert not (tmp_path / "rater2.csv").exists()


# ---------------------------------------------------------------------------
# 10. Civil Comments: _bin_toxicity
# ---------------------------------------------------------------------------

def test_bin_toxicity_zero():
    """0.0 maps to bin 1 (special case)."""
    from src.data.ingest import _bin_toxicity
    assert _bin_toxicity(0.0) == 1


def test_bin_toxicity_boundaries():
    """0.2→1, values just above 0.2→2, 1.0→5."""
    from src.data.ingest import _bin_toxicity
    assert _bin_toxicity(0.2) == 1
    assert _bin_toxicity(0.201) == 2
    assert _bin_toxicity(1.0) == 5


def test_bin_toxicity_full_range():
    """All output values are in 1-5."""
    from src.data.ingest import _bin_toxicity
    import math
    for i in range(101):
        val = i / 100.0
        result = _bin_toxicity(val)
        assert 1 <= result <= 5, f"_bin_toxicity({val}) = {result} out of range"


def test_bin_toxicity_midpoints():
    """Check midpoints of each bin."""
    from src.data.ingest import _bin_toxicity
    # Bin 1: (0.0, 0.2], bin 2: (0.2, 0.4], etc.
    assert _bin_toxicity(0.1) == 1
    assert _bin_toxicity(0.3) == 2
    assert _bin_toxicity(0.5) == 3
    assert _bin_toxicity(0.7) == 4
    assert _bin_toxicity(0.9) == 5


# ---------------------------------------------------------------------------
# 11. datasets.yaml entries: ASAP + Civil Comments
# ---------------------------------------------------------------------------

def test_datasets_yaml_asap_entries():
    """Active ASAP entries (set 1, 3, 5) parse correctly from datasets.yaml."""
    from src.data.schemas import EmotionRegistry
    registry = EmotionRegistry.from_yaml(Path("config/datasets.yaml"))
    expected_max = {1: 6, 3: 4, 5: 5}
    for set_num, label_max in expected_max.items():
        name = f"asap_set{set_num}"
        assert name in registry.datasets, f"Missing {name}"
        cfg = registry.datasets[name]
        assert cfg.label_min == 1
        assert cfg.label_max == label_max
        assert cfg.source == "asap"
        assert cfg.experts == ["rater1", "rater2"]
        assert cfg.prompt_template == "prompts/asap.txt"
        assert cfg.group is None  # no group — sets have different label spaces


# ---------------------------------------------------------------------------
# 13. ASAP ingest_dataset integration with duplicate texts
# ---------------------------------------------------------------------------

def test_ingest_asap_handles_duplicate_texts(tmp_path):
    """ingest_dataset for ASAP respects sample_size even with duplicate essay texts."""
    import csv
    from src.data.ingest import ingest_dataset
    from src.data.schemas import EmotionConfig

    # Create a TSV with duplicate essay texts in set 1
    tsv_path = tmp_path / "training_set_rel3.tsv"
    header = ["essay_id", "essay_set", "essay", "rater1_domain1", "rater2_domain1", "domain1_score"]
    rows = []
    for i in range(20):
        # First 5 essays repeat with different scores
        text = f"Essay text {i % 5}"
        rows.append([str(i + 1), "1", text, str(2 + (i % 11)), str(3 + (i % 10)), str(5)])
    with open(tsv_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    cfg = EmotionConfig(
        label_min=1, label_max=11, source="asap",
        source_path=str(tsv_path), sample_size=10,
        experts=["rater1", "rater2"],
    )
    data_dir = tmp_path / "data"
    ingest_dataset("asap_set1", cfg, data_dir, seed=42)

    # Read reference.csv and verify exactly sample_size items
    ref = data_dir / "asap_set1" / "reference.csv"
    with open(ref) as f:
        reader = csv.DictReader(f)
        items = list(reader)
    assert len(items) == 10

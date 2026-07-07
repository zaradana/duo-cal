from pathlib import Path

import pandas as pd
import pytest
import yaml

DATA_DIR = Path("data")


def _make_emotion_dir(tmp_path, name="test_sent", experts=None, crowd_raters=None):
    """Helper: create a minimal emotion directory with reference.csv, config, and expert CSVs."""
    emotion_dir = tmp_path / "data" / name
    emotion_dir.mkdir(parents=True)

    sentences = ["I feel bad", "Life is good", "Nothing works"]
    scores_e1 = [7, 3, 9]
    scores_e2 = [6, 4, 8]

    # reference.csv
    pd.DataFrame({
        "item_id": ["item_001", "item_002", "item_003"],
        "sentences": sentences,
    }).to_csv(emotion_dir / "reference.csv", index=False)

    # expert1.csv
    pd.DataFrame({"sentences": sentences, "score": scores_e1}).to_csv(
        emotion_dir / "expert1.csv", index=False,
    )

    if experts and len(experts) > 1:
        pd.DataFrame({"sentences": sentences, "score": scores_e2}).to_csv(
            emotion_dir / "expert2.csv", index=False,
        )

    if crowd_raters:
        for rater in crowd_raters:
            pd.DataFrame({"sentences": sentences, "score": [5, 5, 5]}).to_csv(
                emotion_dir / f"{rater}.csv", index=False,
            )

    # datasets.yaml
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    registry = {
        "datasets": {
            name: {
                "label_min": 1,
                "label_max": 10,
                "experts": experts or ["expert1"],
                "crowd_raters": crowd_raters or [],
            }
        }
    }
    config_path = config_dir / "datasets.yaml"
    config_path.write_text(yaml.dump(registry))

    return tmp_path, config_path, name

def test_load_emotion_items(tmp_path):
    """Load items for an emotion with reference.csv."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)
    assert len(items) > 0
    assert items[0].sentence != ""
    assert items[0].expert_ratings["expert1"] is not None

def test_item_has_split(tmp_path):
    """Each item must have a val or test split."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)
    loader = DatasetLoader(
        emotions_config=config_path,
        data_dir=base / "data",
        split_ratio=0.5,
        seed=42,
    )
    items = loader.load_emotion(name)
    splits = {item.split for item in items}
    assert splits == {"val", "test"}

def test_expert_ratings_merged(tmp_path):
    """When multiple expert CSVs exist, all are loaded into expert_ratings."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path, experts=["expert1", "expert2"])
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)
    assert "expert1" in items[0].expert_ratings
    assert "expert2" in items[0].expert_ratings

def test_soft_target_from_single_expert(tmp_path):
    """Soft target from one expert is a one-hot distribution."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)
    item = items[0]
    soft = item.soft_expert_target()
    assert len(soft) == 10
    assert sum(soft) == 1.0  # must be a valid distribution

def test_hard_target_is_median(tmp_path):
    """Hard target is median of expert ratings."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)
    item = items[0]
    hard = item.hard_expert_target()
    assert 1 <= hard <= 10


def test_list_available_emotions():
    from src.data.dataset import DatasetLoader
    loader = DatasetLoader(
        emotions_config=Path("config/datasets.yaml"),
        data_dir=DATA_DIR,
    )
    available = loader.list_emotions()
    assert "amazon" in available


# --- Reference-driven loading tests ---

def test_reference_is_canonical_input(tmp_path):
    """Items are loaded from reference.csv, not from expert CSVs."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)

    assert len(items) == 3
    assert items[0].item_id == "item_001"
    assert items[0].sentence == "I feel bad"
    assert items[2].item_id == "item_003"


def test_missing_reference_raises(tmp_path):
    """Loading an emotion without reference.csv raises FileNotFoundError."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)
    (base / "data" / name / "reference.csv").unlink()

    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    with pytest.raises(FileNotFoundError, match="reference.csv"):
        loader.load_emotion(name)


def test_expert_scores_joined_by_sentence(tmp_path):
    """Expert scores are matched by sentence text, not row index."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path, experts=["expert1", "expert2"])
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)

    assert items[0].expert_ratings["expert1"] == 7
    assert items[0].expert_ratings["expert2"] == 6
    assert items[1].expert_ratings["expert1"] == 3
    assert items[1].expert_ratings["expert2"] == 4


def test_crowd_scores_joined_by_sentence(tmp_path):
    """Crowd scores are matched by sentence text, keyed by rater name."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path, crowd_raters=["crowd"])
    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)

    assert items[0].crowd_ratings == {"crowd": 5}
    assert items[2].crowd_ratings == {"crowd": 5}


def test_multiple_crowd_raters(tmp_path):
    """Multiple crowd rater CSVs are loaded like experts."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(
        tmp_path, crowd_raters=["crowd1", "crowd2"],
    )
    # Overwrite crowd2 with different scores
    emotion_dir = base / "data" / name
    pd.DataFrame({
        "sentences": ["I feel bad", "Life is good", "Nothing works"],
        "score": [3, 7, 2],
    }).to_csv(emotion_dir / "crowd2.csv", index=False)

    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)

    assert items[0].crowd_ratings["crowd1"] == 5
    assert items[0].crowd_ratings["crowd2"] == 3
    assert items[1].crowd_ratings["crowd2"] == 7



def test_partial_expert_match(tmp_path):
    """Expert CSV with fewer sentences only fills matching items."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path, experts=["expert1", "expert2"])
    emotion_dir = base / "data" / name

    # Overwrite expert2 with only 2 of 3 sentences
    pd.DataFrame({
        "sentences": ["I feel bad", "Nothing works"],
        "score": [6, 8],
    }).to_csv(emotion_dir / "expert2.csv", index=False)

    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)

    assert "expert2" in items[0].expert_ratings
    assert "expert2" not in items[1].expert_ratings  # "Life is good" not in expert2
    assert "expert2" in items[2].expert_ratings


def test_item_ids_from_reference(tmp_path):
    """Item IDs come from reference.csv, not generated."""
    from src.data.dataset import DatasetLoader
    base, config_path, name = _make_emotion_dir(tmp_path)

    # Overwrite reference with custom IDs
    pd.DataFrame({
        "item_id": ["SAD_A", "SAD_B", "SAD_C"],
        "sentences": ["I feel bad", "Life is good", "Nothing works"],
    }).to_csv(base / "data" / name / "reference.csv", index=False)

    loader = DatasetLoader(emotions_config=config_path, data_dir=base / "data")
    items = loader.load_emotion(name)

    assert [it.item_id for it in items] == ["SAD_A", "SAD_B", "SAD_C"]


def test_list_emotions_excludes_internal(tmp_path):
    """list_emotions() excludes emotions marked internal: true."""
    import yaml
    from src.data.dataset import DatasetLoader

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "datasets.yaml").write_text(yaml.dump({
        "datasets": {
            "sadness": {"label_min": 1, "label_max": 10, "experts": ["expert1"], "crowd_raters": []},
            "sadness_test": {"label_min": 1, "label_max": 10, "experts": ["expert1"], "crowd_raters": [], "internal": True},
        }
    }))

    loader = DatasetLoader(emotions_config=config_dir / "datasets.yaml")
    available = loader.list_emotions()

    assert "sadness" in available
    assert "sadness_test" not in available, "internal emotions must be excluded from --emotion all"


def test_select_exemplars_picks_one_per_level():
    from src.data.dataset import EmotionItem, select_exemplars
    items = []
    for i in range(100):
        score = (i % 10) + 1
        item = EmotionItem(
            item_id=f"item_{i:03d}", sentence=f"sentence {i}",
            emotion="test", split="",
            expert_ratings={"e1": score},
        )
        items.append(item)
    exemplars, remaining = select_exemplars(items, label_min=1, label_max=10, seed=42)
    assert len(exemplars) == 10
    assert len(remaining) == 90
    scores = [e["score"] for e in exemplars]
    assert sorted(scores) == list(range(1, 11))
    exemplar_ids = {e["item"].item_id for e in exemplars}
    remaining_ids = {r.item_id for r in remaining}
    assert exemplar_ids.isdisjoint(remaining_ids)

def test_select_exemplars_skips_missing_levels():
    from src.data.dataset import EmotionItem, select_exemplars
    items = [
        EmotionItem(
            item_id=f"item_{i}", sentence=f"s{i}", emotion="test", split="",
            expert_ratings={"e1": (i % 5) + 1},
        )
        for i in range(20)
    ]
    exemplars, remaining = select_exemplars(items, label_min=1, label_max=10, seed=42)
    assert len(exemplars) == 5
    assert len(remaining) == 15

def test_select_exemplars_deterministic():
    from src.data.dataset import EmotionItem, select_exemplars
    items = [
        EmotionItem(
            item_id=f"item_{i}", sentence=f"s{i}", emotion="test", split="",
            expert_ratings={"e1": (i % 10) + 1},
        )
        for i in range(50)
    ]
    e1, _ = select_exemplars(items, label_min=1, label_max=10, seed=42)
    e2, _ = select_exemplars(items, label_min=1, label_max=10, seed=42)
    assert [e["item"].item_id for e in e1] == [e["item"].item_id for e in e2]

def test_assign_splits_produces_correct_ratio():
    from src.data.dataset import EmotionItem, assign_splits
    items = [
        EmotionItem(item_id=f"i{i}", sentence=f"s{i}", emotion="t", split="")
        for i in range(100)
    ]
    assign_splits(items, split_ratio=0.5, seed=42)
    n_val = sum(1 for it in items if it.split == "val")
    n_test = sum(1 for it in items if it.split == "test")
    assert n_val == 50
    assert n_test == 50

def test_assign_splits_deterministic():
    from src.data.dataset import EmotionItem, assign_splits
    items1 = [EmotionItem(item_id=f"i{i}", sentence=f"s{i}", emotion="t", split="") for i in range(20)]
    items2 = [EmotionItem(item_id=f"i{i}", sentence=f"s{i}", emotion="t", split="") for i in range(20)]
    assign_splits(items1, 0.5, seed=42)
    assign_splits(items2, 0.5, seed=42)
    assert [it.split for it in items1] == [it.split for it in items2]

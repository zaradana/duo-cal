# tests/test_integration.py
from pathlib import Path

import numpy as np
import pytest


def _fake_results_from_expert(items, expert_name="expert1"):
    """Build fake GenerationResults using an expert's ratings as model predictions."""
    from src.data.schemas import GenerationResult
    results = []
    for item in items:
        score = item.expert_ratings.get(expert_name)
        results.append(GenerationResult(
            model_name=f"{expert_name}_as_model",
            raw_text=str(score) if score is not None else "",
            parsed_label=score,
            parse_success=score is not None,
            label_logprobs=None,
            latency_ms=0.0,
            token_usage=None,
            raw_response=None,
        ))
    return results


def test_full_pipeline_fake_model():
    """End-to-end: load sadness_test data, use expert1 as fake model, calibrate, decode, evaluate."""
    from src.data.dataset import DatasetLoader
    from src.evaluation.decoding import compute_confidence
    from src.evaluation.metrics import compute_point_metrics

    loader = DatasetLoader(
        emotions_config=Path("config/datasets.yaml"),
        split_ratio=0.5,
        seed=42,
    )
    items = loader.load_emotion("sadness_test")
    assert len(items) > 0

    results = _fake_results_from_expert(items, "expert1")

    assert len(results) == len(items)
    assert all(r.parse_success for r in results)

    # Build distributions (no logprobs, so one-hot)
    dists = []
    for r in results:
        dist = [0.0] * 10
        if r.parsed_label is not None:
            dist[r.parsed_label - 1] = 1.0
        dists.append(dist)

    # Decode and evaluate on test split
    test_indices = [i for i, it in enumerate(items) if it.split == "test"]

    preds = []
    targets = []
    for idx in test_indices:
        conf = compute_confidence(dists[idx])
        preds.append(conf["pred_median"])
        targets.append(items[idx].hard_expert_target())

    # sadness_test has 2 experts with intentional disagreement on some items.
    # hard_expert_target() is the median of both experts, so expert1 predictions
    # won't match perfectly. With ~5 test items, 1 mismatch gives MAE ≈ 0.2.
    metrics = compute_point_metrics(preds, targets, metric_names=["mae", "accuracy"])
    assert metrics["mae"] < 0.5
    assert metrics["accuracy"] > 0.5


def test_agreement_with_csv_data():
    """Test agreement computation on sadness_test data."""
    from src.data.dataset import DatasetLoader
    from src.evaluation.agreement import expert_expert_agreement

    loader = DatasetLoader(
        emotions_config=Path("config/datasets.yaml"),
    )
    items = loader.load_emotion("sadness_test")

    # Build a fake second expert with identical ratings to test perfect agreement
    ratings = np.array(
        [[it.expert_ratings["expert1"], it.expert_ratings["expert1"]] for it in items]
    )
    result = expert_expert_agreement(ratings, label_min=1, label_max=10)
    assert result["alpha"] == 1.0
    assert result["kappa"] == 1.0


# ---------------------------------------------------------------------------
# Crowd rater integration tests (sadness_test has crowd1 + crowd2)
# crowd2 has ~40% of scores randomly perturbed from crowd1.
# ---------------------------------------------------------------------------

SADNESS_TEST = "sadness_test"


@pytest.fixture(scope="module")
def sadness_test_items():
    from src.data.dataset import DatasetLoader
    loader = DatasetLoader(emotions_config=Path("config/datasets.yaml"), seed=42)
    return loader.load_emotion(SADNESS_TEST)


def test_crowd_raters_both_loaded(sadness_test_items):
    """Both crowd1 and crowd2 are loaded into crowd_ratings on every item."""
    for item in sadness_test_items:
        assert "crowd1" in item.crowd_ratings, f"crowd1 missing on {item.item_id}"
        assert "crowd2" in item.crowd_ratings, f"crowd2 missing on {item.item_id}"


def test_crowd_ratings_keyed_by_rater_name(sadness_test_items):
    """crowd_ratings is a dict keyed by rater name, not a list."""
    item = sadness_test_items[0]
    assert isinstance(item.crowd_ratings, dict)
    assert set(item.crowd_ratings.keys()) == {"crowd1", "crowd2"}


def test_crowd_ratings_match_csv_values(sadness_test_items):
    """Spot-check: crowd1 and crowd2 scores match known CSV values."""
    by_id = {it.item_id: it for it in sadness_test_items}

    # item_001: crowd1=3, crowd2=1  (crowd2 was perturbed here)
    assert by_id["item_001"].crowd_ratings["crowd1"] == 3
    assert by_id["item_001"].crowd_ratings["crowd2"] == 1

    # item_006: both raters agree at 6
    assert by_id["item_006"].crowd_ratings["crowd1"] == 6
    assert by_id["item_006"].crowd_ratings["crowd2"] == 6


def test_hard_crowd_target_median_of_raters(sadness_test_items):
    """hard_crowd_target() returns the median across all crowd raters."""
    by_id = {it.item_id: it for it in sadness_test_items}

    # item_001: crowd1=3, crowd2=1 → median=2
    assert by_id["item_001"].hard_crowd_target() == 2

    # item_006: crowd1=6, crowd2=6 → median=6
    assert by_id["item_006"].hard_crowd_target() == 6


def test_crowd_raters_absent_for_no_crowd_emotions(tmp_path):
    """Emotions with empty crowd_raters have empty crowd_ratings dicts."""
    import pandas as pd
    import yaml
    from src.data.dataset import DatasetLoader

    # Build a minimal emotion with no crowd_raters
    emotion_dir = tmp_path / "data" / "no_crowd"
    emotion_dir.mkdir(parents=True)
    sentences = ["Sentence A", "Sentence B", "Sentence C"]
    pd.DataFrame({"item_id": ["i1", "i2", "i3"], "sentences": sentences}).to_csv(
        emotion_dir / "reference.csv", index=False
    )
    pd.DataFrame({"sentences": sentences, "score": [3, 5, 7]}).to_csv(
        emotion_dir / "expert1.csv", index=False
    )
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "datasets.yaml").write_text(yaml.dump({
        "datasets": {"no_crowd": {"label_min": 1, "label_max": 10, "experts": ["expert1"], "crowd_raters": []}}
    }))

    loader = DatasetLoader(emotions_config=config_dir / "datasets.yaml", data_dir=tmp_path / "data")
    items = loader.load_emotion("no_crowd")
    for item in items:
        assert item.crowd_ratings == {}, f"Expected empty crowd_ratings on {item.item_id}"


def test_crowd_raters_partially_agree(sadness_test_items):
    """crowd1 and crowd2 disagree on ~17% of items — agreement is high but not perfect."""
    from src.evaluation.agreement import expert_expert_agreement

    crowd1_scores = [it.crowd_ratings["crowd1"] for it in sadness_test_items]
    crowd2_scores = [it.crowd_ratings["crowd2"] for it in sadness_test_items]

    exact_matches = sum(a == b for a, b in zip(crowd1_scores, crowd2_scores))
    agreement_rate = exact_matches / len(sadness_test_items)
    assert 0.5 <= agreement_rate <= 0.95, (
        f"Expected partial agreement between raters, got {agreement_rate:.0%}"
    )

    # Krippendorff alpha should be positive but clearly less than 1.0
    ratings = np.array([[c1, c2] for c1, c2 in zip(crowd1_scores, crowd2_scores)], dtype=float)
    result = expert_expert_agreement(ratings, label_min=1, label_max=10)
    assert 0.0 < result["alpha"] < 1.0
    assert 0.0 < result["kappa"] < 1.0


def test_run_agreement_crowd_sections_present(sadness_test_items):
    """run_baseline_agreement includes crowd_expert; run_model_agreement includes crowd_model."""
    from src.pipeline.pipeline import run_baseline_agreement, run_model_agreement

    test_items = [it for it in sadness_test_items if it.split == "test"]
    assert test_items, "No test-split items in sadness_test"

    model_preds = {
        "crowd1_as_model": [it.crowd_ratings.get("crowd1") for it in sadness_test_items]
    }

    baseline = run_baseline_agreement(sadness_test_items)
    assert "crowd_expert" in baseline, "crowd_expert section missing from baseline"

    model_agr = run_model_agreement(sadness_test_items, model_preds)
    assert "expert_model" in model_agr
    assert "crowd_model" in model_agr, "crowd_model section missing"
    assert "crowd1_as_model" in model_agr["crowd_model"]


def test_crowd_expert_agreement_values(sadness_test_items):
    """crowd-expert agreement is non-trivial and metrics are in valid range."""
    from src.pipeline.pipeline import run_baseline_agreement

    baseline = run_baseline_agreement(sadness_test_items)
    assert "crowd_expert" in baseline
    ce = baseline["crowd_expert"]
    assert "kappa" in ce
    assert "spearman_rho" in ce
    assert "alpha" in ce
    assert -1.0 <= ce["kappa"] <= 1.0
    assert -1.0 <= ce["spearman_rho"] <= 1.0
    assert ce["alpha"] <= 1.0


def test_crowd_model_agreement_with_fake_model(sadness_test_items):
    """End-to-end: fake model from expert1, crowd-model agreement computed in pipeline."""
    from src.evaluation.decoding import decode_median
    from src.pipeline.pipeline import build_distributions, run_model_agreement

    results = _fake_results_from_expert(sadness_test_items, "expert1")

    dists = build_distributions(sadness_test_items, results)
    model_preds = {
        "expert1_as_model": [decode_median(d) for d in dists]
    }

    result = run_model_agreement(sadness_test_items, model_preds)

    assert "crowd_model" in result
    assert "expert1_as_model" in result["crowd_model"]
    cm = result["crowd_model"]["expert1_as_model"]
    assert "kappa" in cm
    assert -1.0 <= cm["kappa"] <= 1.0
    assert -1.0 <= cm["spearman_rho"] <= 1.0


def test_crowd_matrix_shape_in_pipeline(sadness_test_items):
    """Crowd matrix in run_baseline_agreement has correct shape: (n_test_items, n_crowd_raters)."""
    from unittest.mock import patch
    from src.pipeline.pipeline import run_baseline_agreement
    from src.evaluation.agreement import crowd_expert_agreement as real_fn

    test_indices = [i for i, it in enumerate(sadness_test_items) if it.split == "test"]
    n_test = len(test_indices)
    n_raters = 2  # crowd1 and crowd2

    captured = {}

    def spy(crowd_ratings, expert_ratings, **kwargs):
        captured["shape"] = crowd_ratings.shape
        return real_fn(crowd_ratings, expert_ratings, **kwargs)

    with patch("src.pipeline.pipeline.crowd_expert_agreement", side_effect=spy):
        run_baseline_agreement(sadness_test_items)

    assert "shape" in captured, "crowd_expert_agreement was not called"
    assert captured["shape"] == (n_test, n_raters), (
        f"Expected crowd matrix shape ({n_test}, {n_raters}), got {captured['shape']}"
    )

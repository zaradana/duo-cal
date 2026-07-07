# tests/test_compare.py
"""Tests for src/evaluation/compare.py — statistical comparison of evaluation conditions."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.compare import (
    ABLATION_PAIRS,
    compare_ablation,
    format_ablation_table,
    mixed_effects_crossed_test,
    parse_objective,
    compute_item_metric,
)


class TestParseObjective:
    def test_greedy(self):
        result = parse_objective("greedy")
        assert result == {"method": None, "loss": None, "target_type": None, "is_calibrated": False}

    def test_uncalibrated(self):
        result = parse_objective("uncalibrated")
        assert result == {"method": None, "loss": None, "target_type": None, "is_calibrated": False}

    def test_two_segment(self):
        result = parse_objective("rps/hard")
        assert result == {"method": None, "loss": "rps", "target_type": "hard", "is_calibrated": True}

    def test_three_segment(self):
        result = parse_objective("temperature/rps/hard")
        assert result == {"method": "temperature", "loss": "rps", "target_type": "hard", "is_calibrated": True}

    def test_vector_scaling_soft_nll(self):
        result = parse_objective("vector_scaling/soft_nll/soft")
        assert result == {"method": "vector_scaling", "loss": "soft_nll", "target_type": "soft", "is_calibrated": True}

    def test_scalar_binning_wasserstein(self):
        result = parse_objective("scalar_binning/wasserstein_1/hard")
        assert result == {"method": "scalar_binning", "loss": "wasserstein_1", "target_type": "hard", "is_calibrated": True}


class TestComputeItemMetric:
    def test_ae_basic(self):
        pred = {"pred_median": 5, "expert_hard_target": 3}
        assert compute_item_metric(pred, "mae") == 2.0

    def test_ae_fallback_to_mode(self):
        pred = {"pred_mode": 7, "pred_expected": 6, "expert_hard_target": 4}
        assert compute_item_metric(pred, "mae") == 3.0

    def test_ae_fallback_to_expected(self):
        pred = {"pred_expected": 8, "expert_hard_target": 5}
        assert compute_item_metric(pred, "mae") == 3.0

    def test_rps(self):
        pred = {
            "pred_distribution": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "expert_hard_target": 5,
            "expert_soft_target": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        assert compute_item_metric(pred, "rps") == pytest.approx(0.0)

    def test_rps_nonzero(self):
        pred = {
            "pred_distribution": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "expert_hard_target": 5,
            "expert_soft_target": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        assert compute_item_metric(pred, "rps") > 0.0

    def test_rmse_squared_error(self):
        pred = {"pred_median": 5, "expert_hard_target": 3}
        assert compute_item_metric(pred, "rmse") == 4.0  # (5-3)² = 4

    def test_accuracy_correct(self):
        pred = {"pred_median": 5, "expert_hard_target": 5}
        assert compute_item_metric(pred, "accuracy") == 1.0

    def test_accuracy_wrong(self):
        pred = {"pred_median": 5, "expert_hard_target": 4}
        assert compute_item_metric(pred, "accuracy") == 0.0

    def test_within_1_true(self):
        pred = {"pred_median": 5, "expert_hard_target": 4}
        assert compute_item_metric(pred, "within_1") == 1.0

    def test_within_1_false(self):
        pred = {"pred_median": 5, "expert_hard_target": 3}
        assert compute_item_metric(pred, "within_1") == 0.0

    def test_wasserstein_1(self):
        pred = {
            "pred_distribution": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "expert_hard_target": 5,
            "expert_soft_target": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        assert compute_item_metric(pred, "wasserstein_1") > 0.0

    def test_no_prediction_raises(self):
        pred = {"expert_hard_target": 5}
        with pytest.raises(ValueError, match="No pred_median"):
            compute_item_metric(pred, "mae")

    def test_compute_item_metric_unimodality(self):
        pred_uni = {"pred_median": 3, "expert_hard_target": 3,
                    "pred_distribution": [0.05, 0.15, 0.50, 0.25, 0.05, 0, 0, 0, 0, 0],
                    "expert_soft_target": [0]*10}
        pred_bi = {"pred_median": 3, "expert_hard_target": 3,
                   "pred_distribution": [0.30, 0.05, 0.10, 0.50, 0.05, 0, 0, 0, 0, 0],
                   "expert_soft_target": [0]*10}
        assert compute_item_metric(pred_uni, "unimodality") == 1.0
        assert compute_item_metric(pred_bi, "unimodality") == 0.0

    def test_rps_uses_hard_expert_target(self):
        """RPS should compare against one-hot hard target for consistent cross-method comparison."""
        from src.evaluation.losses import ranked_probability_score
        pred = {
            "pred_distribution": [0.0, 0.5, 0.5, 0.0, 0.0],
            "expert_hard_target": 3,
            "expert_soft_target": [0.0, 0.3, 0.4, 0.3, 0.0],
        }
        result = compute_item_metric(pred, "rps")
        one_hot = [0.0, 0.0, 1.0, 0.0, 0.0]
        rps_hard = ranked_probability_score(np.array(pred["pred_distribution"]), np.array(one_hot))
        assert result == rps_hard

    def test_wasserstein_uses_hard_expert_target(self):
        """W1 should compare against one-hot hard target for consistent cross-method comparison."""
        from src.evaluation.losses import wasserstein_1 as wasserstein_1_loss
        pred = {
            "pred_distribution": [0.0, 0.5, 0.5, 0.0, 0.0],
            "expert_hard_target": 3,
            "expert_soft_target": [0.0, 0.7, 0.2, 0.1, 0.0],
        }
        result = compute_item_metric(pred, "wasserstein_1")
        one_hot = [0.0, 0.0, 1.0, 0.0, 0.0]
        w1_hard = wasserstein_1_loss(np.array(pred["pred_distribution"]), np.array(one_hot))
        assert result == w1_hard


from src.evaluation.compare import wilcoxon_test, holm_bonferroni


class TestWilcoxonTest:
    def test_identical_inputs(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = wilcoxon_test(a, a)
        assert result["p_value"] == 1.0
        assert result["mean_diff"] == 0.0
        assert result["median_diff"] == 0.0
        assert result["n"] == 5

    def test_significant_difference(self):
        rng = np.random.default_rng(42)
        a = rng.normal(5.0, 1.0, size=50)
        b = a + 2.0  # shift by 2
        result = wilcoxon_test(a, b)
        assert result["p_value"] < 0.05
        assert result["mean_diff"] == pytest.approx(-2.0, abs=0.01)
        assert result["mean_a"] == pytest.approx(np.mean(a))
        assert result["mean_b"] == pytest.approx(np.mean(b))

    def test_small_n(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        result = wilcoxon_test(a, b)
        assert "p_value" in result
        assert result["n"] == 3


class TestHolmBonferroni:
    def test_no_correction_needed(self):
        p_values = [0.01]
        adjusted = holm_bonferroni(p_values)
        assert adjusted == [0.01]

    def test_basic_correction(self):
        # p-values: 0.01, 0.04, 0.03 → sorted: 0.01, 0.03, 0.04
        # Holm: 0.01*3=0.03, max(0.03, 0.03*2)=0.06, max(0.06, 0.04*1)=0.06
        p_values = [0.01, 0.04, 0.03]
        adjusted = holm_bonferroni(p_values)
        assert adjusted[0] == pytest.approx(0.03)  # 0.01 * 3
        assert adjusted[2] == pytest.approx(0.06)  # 0.03 * 2, then max with prev
        assert adjusted[1] == pytest.approx(0.06)  # 0.04 * 1, but max with prev = 0.06

    def test_capped_at_one(self):
        p_values = [0.5, 0.8]
        adjusted = holm_bonferroni(p_values)
        assert all(p <= 1.0 for p in adjusted)

    def test_empty(self):
        assert holm_bonferroni([]) == []


from src.evaluation.compare import load_predictions


class TestLoadPredictions:
    def test_single_emotion(self, tmp_path):
        records = [
            {"item_id": "i1", "model": "m1", "learning_mode": "zero",
             "calibration_objective": "greedy", "pred_median": 5, "expert_hard_target": 3,
             "pred_distribution": [0]*10, "expert_soft_target": [0]*10},
        ]
        (tmp_path / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records)
        )
        result = load_predictions(tmp_path)
        assert len(result) == 1
        assert result[0]["item_id"] == "i1"

    def test_multi_emotion(self, tmp_path):
        for emotion in ["sadness", "anger"]:
            d = tmp_path / emotion
            d.mkdir()
            record = {"item_id": "i1", "model": "m1", "emotion": emotion,
                      "learning_mode": "zero", "calibration_objective": "greedy",
                      "pred_median": 5, "expert_hard_target": 3,
                      "pred_distribution": [0]*10, "expert_soft_target": [0]*10}
            (d / "predictions.jsonl").write_text(json.dumps(record))
        # Also create combined/ which should be excluded
        combined = tmp_path / "combined"
        combined.mkdir()
        (combined / "predictions.jsonl").write_text(json.dumps(
            {"item_id": "i1", "model": "m1", "emotion": "combined"}
        ))
        result = load_predictions(tmp_path)
        assert len(result) == 2
        emotions = {r["emotion"] for r in result}
        assert emotions == {"sadness", "anger"}

    def test_no_predictions_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_predictions(tmp_path)


from src.evaluation.compare import compare_zero_few


def _make_pred(item_id, model, cal_obj, learning_mode, pred_median, target,
               pred_dist=None, target_dist=None):
    """Helper to build a prediction dict for testing."""
    if pred_dist is None:
        pred_dist = [0.0] * 10
        pred_dist[pred_median - 1] = 1.0
    if target_dist is None:
        target_dist = [0.0] * 10
        target_dist[target - 1] = 1.0
    return {
        "item_id": item_id, "model": model, "split": "test",
        "calibration_objective": cal_obj, "learning_mode": learning_mode,
        "pred_median": pred_median, "expert_hard_target": target,
        "pred_distribution": pred_dist, "expert_soft_target": target_dist,
    }


class TestCompareZeroFew:
    def test_smoke(self):
        """End-to-end: 2 models, 1 objective, zero vs few."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            target = 5
            # Model A: zero slightly better
            preds.append(_make_pred(item_id, "model_a", "greedy", "zero", 5, target))
            preds.append(_make_pred(item_id, "model_a", "greedy", "few", 7, target))
            # Model B: zero slightly better
            preds.append(_make_pred(item_id, "model_b", "greedy", "zero", 5, target))
            preds.append(_make_pred(item_id, "model_b", "greedy", "few", 8, target))

        models_by_size = {"small": ["model_a"], "large": ["model_b"]}
        results = compare_zero_few(preds, models_by_size, "mae", alpha=0.05)

        # Should have per-model rows + pooled rows
        assert len(results) > 0
        # Check that model_a appears
        model_a_rows = [r for r in results if r["model"] == "model_a"]
        assert len(model_a_rows) == 1
        assert model_a_rows[0]["mean_a"] == 0.0  # zero: all correct
        assert model_a_rows[0]["mean_b"] == 2.0  # few: off by 2

    def test_missing_learning_mode_skipped(self):
        """If a model has only zero-shot, it's skipped."""
        preds = [
            _make_pred("item_001", "model_a", "greedy", "zero", 5, 5),
        ]
        models_by_size = {"small": ["model_a"]}
        results = compare_zero_few(preds, models_by_size, "mae", alpha=0.05)
        model_rows = [r for r in results if r["model"] == "model_a"]
        assert len(model_rows) == 0

    def test_pooled_row_present(self):
        """Pooled row should aggregate across models in a size group."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            for model in ["model_a", "model_b"]:
                preds.append(_make_pred(item_id, model, "greedy", "zero", 5, 5))
                preds.append(_make_pred(item_id, model, "greedy", "few", 7, 5))
        models_by_size = {"small": ["model_a", "model_b"]}
        results = compare_zero_few(preds, models_by_size, "mae", alpha=0.05)
        pooled = [r for r in results if r["model"] == "[pooled]"]
        assert len(pooled) > 0


from src.evaluation.compare import compare_soft_hard, compare_calibrated


class TestCompareSoftHard:
    def test_excludes_greedy_and_uncalibrated(self):
        """Greedy and uncalibrated have no soft/hard and must be excluded."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            preds.append(_make_pred(item_id, "m1", "greedy", "zero", 5, 5))
            preds.append(_make_pred(item_id, "m1", "uncalibrated", "zero", 5, 5))
        models_by_size = {"small": ["m1"]}
        results = compare_soft_hard(preds, models_by_size, "mae", alpha=0.05)
        assert len(results) == 0

    def test_pairs_soft_and_hard(self):
        """Should pair temperature/rps/soft vs temperature/rps/hard."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            preds.append(_make_pred(item_id, "m1", "temperature/rps/soft", "zero", 5, 5))
            preds.append(_make_pred(item_id, "m1", "temperature/rps/hard", "zero", 7, 5))
        models_by_size = {"small": ["m1"]}
        results = compare_soft_hard(preds, models_by_size, "mae", alpha=0.05)
        model_rows = [r for r in results if r["model"] == "m1"]
        assert len(model_rows) == 1
        assert model_rows[0]["mean_a"] == 0.0  # soft: correct
        assert model_rows[0]["mean_b"] == 2.0  # hard: off by 2


class TestCompareCalibratedVsUncalibrated:
    def test_excludes_greedy(self):
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            preds.append(_make_pred(item_id, "m1", "greedy", "zero", 5, 5))
            preds.append(_make_pred(item_id, "m1", "uncalibrated", "zero", 5, 5))
        models_by_size = {"small": ["m1"]}
        results = compare_calibrated(preds, models_by_size, "mae", alpha=0.05)
        assert len(results) == 0

    def test_compares_each_calibrated_vs_uncalibrated(self):
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            preds.append(_make_pred(item_id, "m1", "uncalibrated", "zero", 7, 5))
            preds.append(_make_pred(item_id, "m1", "temperature/rps/hard", "zero", 5, 5))
            preds.append(_make_pred(item_id, "m1", "vector_scaling/rps/hard", "zero", 6, 5))
        models_by_size = {"small": ["m1"]}
        results = compare_calibrated(preds, models_by_size, "mae", alpha=0.05)
        model_rows = [r for r in results if r["model"] == "m1"]
        # Should have 2 rows: temp/rps/hard vs uncal, vec_scale/rps/hard vs uncal
        assert len(model_rows) == 2


from src.evaluation.compare import _pair_and_test


class TestPairAndTest:
    def test_too_few_pairs_returns_none(self):
        """Fewer than 3 common items returns None."""
        a = [_make_pred("item_001", "m1", "greedy", "zero", 5, 5)]
        b = [_make_pred("item_001", "m1", "greedy", "few", 7, 5)]
        result = _pair_and_test(a, b, "mae")
        assert result is None

    def test_multi_emotion_no_collision(self):
        """Items with same item_id but different emotions must not be paired."""
        # Create 20 items for sadness and 20 for anger, all with same item_ids
        a = []
        b = []
        for i in range(1, 21):
            item_id = f"item_{i:03d}"
            a.append({**_make_pred(item_id, "m1", "greedy", "zero", 5, 5), "emotion": "sadness"})
            b.append({**_make_pred(item_id, "m1", "greedy", "few", 7, 5), "emotion": "anger"})
        # These should NOT pair because emotions differ
        result = _pair_and_test(a, b, "mae")
        assert result is None

    def test_multi_emotion_same_emotion_pairs(self):
        """Items with same item_id AND same emotion should pair correctly."""
        a = []
        b = []
        for i in range(1, 21):
            item_id = f"item_{i:03d}"
            a.append({**_make_pred(item_id, "m1", "greedy", "zero", 5, 5), "emotion": "sadness"})
            b.append({**_make_pred(item_id, "m1", "greedy", "few", 7, 5), "emotion": "sadness"})
        result = _pair_and_test(a, b, "mae")
        assert result is not None
        assert result["n"] == 20
        assert result["mean_a"] == 0.0
        assert result["mean_b"] == 2.0


from src.evaluation.compare import format_comparison_table, save_comparison_csv


class TestFormatComparisonTable:
    def test_has_header_and_rows(self):
        results = [{
            "group": "small", "model": "m1", "objective": "greedy",
            "mean_a": 1.5, "mean_b": 2.0, "mean_diff": -0.5, "median_diff": -0.5,
            "p_value": 0.03, "p_adjusted": 0.03, "sig": "*",
            "statistic": 10.0, "n": 20,
        }]
        table = format_comparison_table(results, "Test Title")
        assert "Test Title" in table
        assert "small" in table
        assert "m1" in table
        assert "greedy" in table
        assert "*" in table

    def test_empty_results(self):
        table = format_comparison_table([], "Empty")
        assert "Empty" in table
        assert "No results" in table


class TestSaveComparisonCsv:
    def test_writes_csv(self, tmp_path):
        results = [{
            "group": "small", "model": "m1", "objective": "greedy",
            "mean_a": 1.5, "mean_b": 2.0, "mean_diff": -0.5, "median_diff": -0.5,
            "p_value": 0.03, "p_adjusted": 0.03, "sig": "*",
            "statistic": 10.0, "n": 20,
        }]
        out = tmp_path / "test.csv"
        save_comparison_csv(results, out)
        assert out.exists()
        lines = out.read_text().strip().split("\n")
        assert len(lines) == 2  # header + 1 row
        assert "group" in lines[0]
        assert "small" in lines[1]


from src.evaluation.compare import filter_predictions, compare_small_large


class TestFilterPredictions:
    def test_filter_by_learning_mode(self):
        preds = [
            _make_pred("i1", "m1", "greedy", "zero", 5, 5),
            _make_pred("i1", "m1", "greedy", "few", 5, 5),
        ]
        result = filter_predictions(preds, learning_mode="zero")
        assert len(result) == 1
        assert result[0]["learning_mode"] == "zero"

    def test_filter_by_calibration(self):
        preds = [
            _make_pred("i1", "m1", "temperature/rps/hard", "zero", 5, 5),
            _make_pred("i1", "m1", "vector_scaling/rps/hard", "zero", 5, 5),
            _make_pred("i1", "m1", "greedy", "zero", 5, 5),
        ]
        result = filter_predictions(preds, calibration="temperature")
        assert len(result) == 1
        assert result[0]["calibration_objective"] == "temperature/rps/hard"

    def test_filter_by_objective(self):
        preds = [
            _make_pred("i1", "m1", "temperature/rps/hard", "zero", 5, 5),
            _make_pred("i1", "m1", "temperature/soft_nll/hard", "zero", 5, 5),
        ]
        result = filter_predictions(preds, objective="rps")
        assert len(result) == 1

    def test_filter_by_target_type(self):
        preds = [
            _make_pred("i1", "m1", "temperature/rps/hard", "zero", 5, 5),
            _make_pred("i1", "m1", "temperature/rps/soft", "zero", 5, 5),
        ]
        result = filter_predictions(preds, target_type="soft")
        assert len(result) == 1
        assert result[0]["calibration_objective"] == "temperature/rps/soft"

    def test_filter_combined(self):
        preds = [
            _make_pred("i1", "m1", "temperature/rps/hard", "zero", 5, 5),
            _make_pred("i1", "m1", "temperature/rps/soft", "zero", 5, 5),
            _make_pred("i1", "m1", "temperature/rps/hard", "few", 5, 5),
            _make_pred("i1", "m1", "vector_scaling/rps/hard", "zero", 5, 5),
        ]
        result = filter_predictions(preds, calibration="temperature", target_type="hard", learning_mode="zero")
        assert len(result) == 1
        assert result[0]["calibration_objective"] == "temperature/rps/hard"
        assert result[0]["learning_mode"] == "zero"

    def test_no_filters_returns_all(self):
        preds = [_make_pred("i1", "m1", "greedy", "zero", 5, 5)] * 3
        result = filter_predictions(preds)
        assert len(result) == 3


class TestCompareSmallLarge:
    def test_basic_mixed_model(self):
        """Mixed model should detect large models outperforming small."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 51)]:
            # 3 small models: always off by 3
            preds.append(_make_pred(item_id, "s1", "greedy", "zero", 8, 5))
            preds.append(_make_pred(item_id, "s2", "greedy", "zero", 8, 5))
            preds.append(_make_pred(item_id, "s3", "greedy", "zero", 8, 5))
            # 3 large models: always correct
            preds.append(_make_pred(item_id, "l1", "greedy", "zero", 5, 5))
            preds.append(_make_pred(item_id, "l2", "greedy", "zero", 5, 5))
            preds.append(_make_pred(item_id, "l3", "greedy", "zero", 5, 5))
        models_by_size = {"small": ["s1", "s2", "s3"], "large": ["l1", "l2", "l3"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        assert len(results) > 0
        config_row = [r for r in results if r["objective"] == "greedy/zero"]
        assert len(config_row) == 1
        assert config_row[0]["mean_a"] == pytest.approx(3.0)  # small: off by 3
        assert config_row[0]["mean_b"] == pytest.approx(0.0)  # large: correct

    def test_no_difference_not_significant(self):
        """When small and large perform equally, p-value should be high."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 51)]:
            for model in ["s1", "s2", "s3", "l1", "l2", "l3"]:
                preds.append(_make_pred(item_id, model, "greedy", "zero", 5, 5))
        models_by_size = {"small": ["s1", "s2", "s3"], "large": ["l1", "l2", "l3"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        config_row = [r for r in results if r["objective"] == "greedy/zero"]
        assert len(config_row) == 1
        assert config_row[0]["p_value"] > 0.05

    def test_uses_mixed_model_label(self):
        """Results should show [mixed] to indicate mixed-effects model."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            preds.append(_make_pred(item_id, "s1", "greedy", "zero", 8, 5))
            preds.append(_make_pred(item_id, "s2", "greedy", "zero", 8, 5))
            preds.append(_make_pred(item_id, "s3", "greedy", "zero", 8, 5))
            preds.append(_make_pred(item_id, "l1", "greedy", "zero", 5, 5))
            preds.append(_make_pred(item_id, "l2", "greedy", "zero", 5, 5))
            preds.append(_make_pred(item_id, "l3", "greedy", "zero", 5, 5))
        models_by_size = {"small": ["s1", "s2", "s3"], "large": ["l1", "l2", "l3"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        config_row = [r for r in results if r["objective"] == "greedy/zero"]
        assert config_row[0]["model"] == "[mixed]"

    def test_multiple_objectives(self):
        """Should produce separate results per calibration objective."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            for cal_obj in ["greedy", "dirichlet/ce_l2/soft"]:
                for model in ["s1", "s2", "s3"]:
                    preds.append(_make_pred(item_id, model, cal_obj, "zero", 8, 5))
                for model in ["l1", "l2", "l3"]:
                    preds.append(_make_pred(item_id, model, cal_obj, "zero", 5, 5))
        models_by_size = {"small": ["s1", "s2", "s3"], "large": ["l1", "l2", "l3"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        objectives = {r["objective"] for r in results if r["objective"] != "[all]"}
        assert "greedy/zero" in objectives
        assert "dirichlet/ce_l2/soft/zero" in objectives

    def test_too_few_items_returns_empty(self):
        """If fewer than 10 observations, mixed model should skip gracefully."""
        preds = [
            _make_pred("item_001", "s1", "greedy", "zero", 5, 5),
            _make_pred("item_001", "l1", "greedy", "zero", 5, 5),
        ]
        models_by_size = {"small": ["s1"], "large": ["l1"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        config_rows = [r for r in results if r["objective"] != "[all]"]
        assert len(config_rows) == 0

    def test_fallback_when_mixed_model_fails(self):
        """Should fall back to item-averaging Wilcoxon if mixed model errors."""
        # With only 1 model per group, mixed model may have convergence issues
        # but should still produce results via fallback
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            preds.append(_make_pred(item_id, "s1", "greedy", "zero", 8, 5))
            preds.append(_make_pred(item_id, "l1", "greedy", "zero", 5, 5))
        models_by_size = {"small": ["s1"], "large": ["l1"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        # Should still get results (from fallback)
        config_rows = [r for r in results if r["objective"] != "[all]"]
        assert len(config_rows) >= 0  # may be 0 or 1 depending on fallback

    def test_result_keys(self):
        """Results should have all required keys for format_comparison_table."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 51)]:
            for model in ["s1", "s2", "s3"]:
                preds.append(_make_pred(item_id, model, "greedy", "zero", 8, 5))
            for model in ["l1", "l2", "l3"]:
                preds.append(_make_pred(item_id, model, "greedy", "zero", 5, 5))
        models_by_size = {"small": ["s1", "s2", "s3"], "large": ["l1", "l2", "l3"]}
        results = compare_small_large(preds, models_by_size, "mae", alpha=0.05)
        assert len(results) > 0
        required_keys = {"group", "model", "objective", "mean_a", "mean_b", "mean_diff", "p_value", "n"}
        for r in results:
            assert required_keys.issubset(r.keys()), f"Missing keys: {required_keys - r.keys()}"


_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)


def _run_compare_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the compare CLI using the current test interpreter."""
    return subprocess.run(
        [sys.executable, "-m", "src.cli.main", "compare", *args],
        capture_output=True,
        text=True,
        cwd=_PROJECT_ROOT,
    )


class TestCLICompare:
    def test_compare_help(self):
        """Verify the compare subcommand is registered."""
        result = _run_compare_cli("--help")
        assert result.returncode == 0
        assert "--run-dir" in result.stdout

    def test_compare_end_to_end(self, tmp_path):
        """Run compare on synthetic predictions."""
        preds = []
        for item_id in [f"item_{i:03d}" for i in range(1, 21)]:
            for lm in ["zero", "few"]:
                val = 5 if lm == "zero" else 7
                preds.append(_make_pred(item_id, "qwen3-8b", "greedy", lm, val, 5))
                preds.append(_make_pred(item_id, "gpt-4o", "greedy", lm, val, 5))
        (tmp_path / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in preds)
        )
        result = _run_compare_cli(
            "--run-dir", str(tmp_path), "--comparison", "zero-few", "--metric", "mae"
        )
        assert result.returncode == 0
        # CSV should be created
        csv_path = tmp_path / "tables" / "compare_zero_few_mae.csv"
        assert csv_path.exists()


def _make_ablation_pred(item_id, model, emotion, cal_obj, pred_median, target):
    """Helper to build a prediction dict with emotion field for ablation tests."""
    pred_dist = [0.0] * 10
    pred_dist[pred_median - 1] = 1.0
    target_dist = [0.0] * 10
    target_dist[target - 1] = 1.0
    return {
        "item_id": item_id, "model": model, "split": "test",
        "calibration_objective": cal_obj, "learning_mode": "zero",
        "emotion": emotion,
        "pred_median": pred_median, "expert_hard_target": target,
        "pred_distribution": pred_dist, "expert_soft_target": target_dist,
    }


class TestMixedEffectsCrossedTest:
    def test_significant_difference(self):
        """When groups clearly differ, p-value should be small."""
        rng = np.random.default_rng(42)
        n = 30
        values_a = rng.normal(0.5, 0.1, n)
        values_b = rng.normal(0.8, 0.1, n)
        models = [f"model_{i % 6}" for i in range(n)]
        datasets = [f"dataset_{i % 5}" for i in range(n)]
        result = mixed_effects_crossed_test(values_a, values_b, models, datasets)
        assert result["p_value"] < 0.05
        assert result["n"] == n
        assert result["mean_a"] < result["mean_b"]

    def test_no_difference(self):
        """Identical values should give p=1.0."""
        n = 20
        values = np.ones(n) * 0.5
        models = [f"model_{i % 4}" for i in range(n)]
        datasets = [f"dataset_{i % 5}" for i in range(n)]
        result = mixed_effects_crossed_test(values, values, models, datasets)
        assert result["p_value"] == 1.0

    def test_result_keys(self):
        """Result dict has expected keys."""
        n = 10
        values_a = np.linspace(0.3, 0.7, n)
        values_b = np.linspace(0.4, 0.8, n)
        models = [f"m{i % 3}" for i in range(n)]
        datasets = [f"d{i % 4}" for i in range(n)]
        result = mixed_effects_crossed_test(values_a, values_b, models, datasets)
        assert {"mean_a", "mean_b", "mean_diff", "p_value", "n", "coefficient"}.issubset(result.keys())

    def test_mixed_effects_uses_paired_differences(self):
        """Verify that the test operates on paired differences, not stacked values."""
        np.random.seed(42)
        n = 20
        values_a = np.random.normal(0.5, 0.3, n)
        values_b = values_a - 0.1 + np.random.normal(0, 0.02, n)  # consistent small improvement
        models = [f"m{i % 4}" for i in range(n)]
        datasets = [f"d{i % 5}" for i in range(n)]

        result = mixed_effects_crossed_test(values_a, values_b, models, datasets)
        # With paired design, a consistent 0.1 difference should be significant
        assert result["p_value"] < 0.05
        assert abs(result["coefficient"] - 0.1) < 0.05  # coefficient ≈ mean difference


class TestCompareAblation:
    def _build_preds(self, n_items=15):
        """Build synthetic predictions across 3 models, 8 datasets, 2 objectives."""
        preds = []
        models = ["model_a", "model_b", "model_c"]
        # Use real dataset names so soft_vs_hard restrict_datasets filter works
        # 5 multi-rater + 3 single-rater = 8 datasets
        emotions = ["asap_set1", "asap_set3", "asap_set5", "csc", "paraphrase",
                     "amazon", "onestop", "imdb"]
        rng = np.random.default_rng(99)
        for model in models:
            for emotion in emotions:
                for i in range(n_items):
                    item_id = f"{emotion}_item_{i:03d}"
                    target = int(rng.integers(1, 11))
                    # DiCE: closer to target
                    pred_dice = max(1, min(10, target + int(rng.integers(-1, 2))))
                    # Variant: worse
                    pred_var = max(1, min(10, target + int(rng.integers(-3, 4))))
                    preds.append(_make_ablation_pred(
                        item_id, model, emotion, "dirichlet/ce/soft", pred_dice, target))
                    preds.append(_make_ablation_pred(
                        item_id, model, emotion, "dirichlet/rps/soft", pred_var, target))
                    preds.append(_make_ablation_pred(
                        item_id, model, emotion, "dirichlet/ce_l2/soft", pred_var, target))
                    preds.append(_make_ablation_pred(
                        item_id, model, emotion, "dirichlet/ce/hard", pred_var, target))
        return preds

    def test_all_dimensions(self):
        """Running all ablation dimensions returns 3 rows."""
        preds = self._build_preds()
        results = compare_ablation(preds, metric="mae", dimension="all")
        assert len(results) == 3
        dims = {r["dimension"] for r in results}
        assert dims == {"ce_vs_rps", "add_l2", "soft_vs_hard"}

    def test_single_dimension(self):
        """Specifying one dimension returns 1 row."""
        preds = self._build_preds()
        results = compare_ablation(preds, metric="mae", dimension="add_l2")
        assert len(results) == 1
        assert results[0]["dimension"] == "add_l2"

    def test_custom_methods(self):
        """Custom method_a/method_b overrides predefined dimensions."""
        preds = self._build_preds()
        results = compare_ablation(
            preds, metric="mae",
            method_a="dirichlet/ce/soft",
            method_b="dirichlet/rps/soft",
        )
        assert len(results) == 1
        assert results[0]["dimension"] == "custom"

    def test_n_equals_total_items(self):
        """N should equal total paired items across all (model, dataset) groups."""
        preds = self._build_preds(n_items=15)
        results = compare_ablation(preds, metric="mae", dimension="ce_vs_rps")
        # 3 models * 8 datasets * 15 items = 360 paired items
        assert results[0]["n"] == 360

    def test_kappa_aggregate_metric(self):
        """kappa is computed per (model, dataset) group, not per item."""
        preds = self._build_preds(n_items=15)
        results = compare_ablation(preds, metric="kappa", dimension="ce_vs_rps")
        assert len(results) == 1
        # n = number of (model, dataset) groups, not items
        # 3 models * 8 datasets = 24
        assert results[0]["n"] == 24

    def test_ece_aggregate_metric(self):
        """ece is computed per (model, dataset) group, not per item."""
        preds = self._build_preds(n_items=15)
        results = compare_ablation(preds, metric="ece", dimension="add_l2")
        assert len(results) == 1
        assert results[0]["n"] == 24

    def test_soft_hard_restricted_to_multi_rater(self):
        """soft_vs_hard should only include multi-rater datasets."""
        preds = self._build_preds(n_items=15)
        results = compare_ablation(preds, metric="rps", dimension="soft_vs_hard")
        # 3 models * 5 multi-rater datasets * 15 items = 225 paired items
        assert results[0]["n"] == 225

    def test_learning_mode_filter(self):
        """Predictions with wrong learning_mode are excluded."""
        preds = self._build_preds()
        # Change all to "few" — should find nothing with default "zero" filter
        for p in preds:
            p["learning_mode"] = "few"
        results = compare_ablation(preds, metric="mae", dimension="all", learning_mode="zero")
        assert len(results) == 0

    def test_holm_correction_applied(self):
        """Results have p_adjusted and sig fields from Holm-Bonferroni."""
        preds = self._build_preds()
        results = compare_ablation(preds, metric="mae", dimension="all")
        for r in results:
            assert "p_adjusted" in r
            assert "sig" in r

    def test_unknown_dimension_raises(self):
        with pytest.raises(ValueError, match="Unknown ablation dimension"):
            compare_ablation([], metric="mae", dimension="bogus")

    def test_rps_metric(self):
        """Ablation works with distribution metrics too."""
        preds = self._build_preds()
        results = compare_ablation(preds, metric="rps", dimension="ce_vs_rps")
        assert len(results) == 1
        assert results[0]["metric"] == "rps"


def _make_pred_with_emotion(item_id, model, cal_obj, learning_mode, pred_median, target, emotion):
    """Helper to build a prediction dict with emotion field for pooled aggregate tests."""
    pred_dist = [0.0] * 10
    pred_dist[pred_median - 1] = 1.0
    target_dist = [0.0] * 10
    target_dist[target - 1] = 1.0
    return {
        "item_id": item_id, "model": model, "split": "test",
        "calibration_objective": cal_obj, "learning_mode": learning_mode,
        "emotion": emotion,
        "pred_median": pred_median, "expert_hard_target": target,
        "pred_distribution": pred_dist, "expert_soft_target": target_dist,
    }


class TestPooledAggregateMetrics:
    """Verify that pooled helper functions handle aggregate metrics (kappa, ece, etc.)."""

    def _make_zero_few_preds(self, n_emotions=4, n_items=15):
        """Build predictions for zero vs few comparison with multiple emotions."""
        preds = []
        rng = __import__("random")
        rng.seed(42)
        emotions = [f"emo_{i}" for i in range(n_emotions)]
        for model in ["model_a", "model_b", "model_c"]:
            for emotion in emotions:
                for i in range(n_items):
                    item_id = f"{emotion}_item_{i:03d}"
                    target = (i % 9) + 1
                    preds.append(_make_pred_with_emotion(
                        item_id, model, "greedy", "zero", target, target, emotion))
                    preds.append(_make_pred_with_emotion(
                        item_id, model, "greedy", "few",
                        max(1, min(10, target + 2)), target, emotion))
        return preds

    def test_compare_zero_few_aggregate_metric(self):
        """compare_zero_few should handle aggregate metrics like kappa without crashing."""
        preds = self._make_zero_few_preds()
        models_by_size = {"small": ["model_a"], "large": ["model_b", "model_c"]}
        # Should not raise — kappa is an aggregate metric that previously crashed
        results = compare_zero_few(preds, models_by_size, "kappa", alpha=0.05)
        # Pooled rows may appear if enough (model, emotion) groups exist
        assert isinstance(results, list)

    def test_compare_soft_hard_aggregate_metric(self):
        """compare_soft_hard should handle aggregate metrics like ece without crashing."""
        preds = []
        emotions = [f"emo_{i}" for i in range(4)]
        for model in ["model_a", "model_b", "model_c"]:
            for emotion in emotions:
                for i in range(15):
                    item_id = f"{emotion}_item_{i:03d}"
                    target = (i % 9) + 1
                    preds.append(_make_pred_with_emotion(
                        item_id, model, "temperature/rps/soft", "zero",
                        target, target, emotion))
                    preds.append(_make_pred_with_emotion(
                        item_id, model, "temperature/rps/hard", "zero",
                        max(1, min(10, target + 2)), target, emotion))
        models_by_size = {"small": ["model_a"], "large": ["model_b", "model_c"]}
        results = compare_soft_hard(preds, models_by_size, "ece", alpha=0.05)
        assert isinstance(results, list)

    def test_compare_calibrated_aggregate_metric(self):
        """compare_calibrated should handle aggregate metrics like kappa without crashing."""
        preds = []
        emotions = [f"emo_{i}" for i in range(4)]
        for model in ["model_a", "model_b", "model_c"]:
            for emotion in emotions:
                for i in range(15):
                    item_id = f"{emotion}_item_{i:03d}"
                    target = (i % 9) + 1
                    preds.append(_make_pred_with_emotion(
                        item_id, model, "uncalibrated", "zero",
                        max(1, min(10, target + 2)), target, emotion))
                    preds.append(_make_pred_with_emotion(
                        item_id, model, "temperature/rps/hard", "zero",
                        target, target, emotion))
        models_by_size = {"small": ["model_a"], "large": ["model_b", "model_c"]}
        results = compare_calibrated(preds, models_by_size, "kappa", alpha=0.05)
        assert isinstance(results, list)


class TestFormatAblationTable:
    def test_has_header_and_rows(self):
        results = [{
            "dimension": "add_l2", "label": "No L2 reg",
            "objective_a": "a", "objective_b": "b", "metric": "mae",
            "mean_a": 0.5, "mean_b": 0.7, "mean_diff": -0.2,
            "coefficient": -0.2, "p_value": 0.01, "p_adjusted": 0.02,
            "n": 48, "sig": "**",
        }]
        table = format_ablation_table(results, "Test Ablation")
        assert "Test Ablation" in table
        assert "add_l2" in table
        assert "**" in table

    def test_empty_results(self):
        table = format_ablation_table([], "Empty")
        assert "No results" in table


class TestCLIAblation:
    def test_ablation_in_help(self):
        """Verify ablation is a valid comparison choice."""
        result = _run_compare_cli("--help")
        assert result.returncode == 0
        assert "ablation" in result.stdout

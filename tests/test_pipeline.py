"""Tests for src/pipeline.py."""
import numpy as np

from src.evaluation.calibration import TemperatureCalibrator
from src.data.dataset import EmotionItem
from src.data.schemas import CalibrationConfig, GenerationResult, TauSearchConfig


def test_calibrate_passes_tau_config(monkeypatch, make_emotion_item, make_generation_result):
    """TauSearchConfig from CalibrationConfig must be forwarded to TemperatureCalibrator."""
    from src.pipeline.pipeline import calibrate_distributions

    captured = {}
    original_init = TemperatureCalibrator.__init__

    def spy_init(self, tau_config=None):
        captured["tau_config"] = tau_config
        original_init(self, tau_config=tau_config)

    monkeypatch.setattr("src.pipeline.pipeline.TemperatureCalibrator.__init__", spy_init)

    items = [make_emotion_item(item_id="a", split="val"), make_emotion_item(item_id="b", split="test")]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0}),
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0}),
    ]
    dists = [[0.1] * 10, [0.1] * 10]

    config = CalibrationConfig(
        tau_search=TauSearchConfig(refine_step=0.2, refine_max=15.0),
    )
    calibrate_distributions(items, results, dists, config)
    assert captured["tau_config"] is config.tau_search
    assert captured["tau_config"].refine_step == 0.2
    assert captured["tau_config"].refine_max == 15.0


def test_run_baseline_agreement():
    from src.pipeline.pipeline import run_baseline_agreement

    items = [
        EmotionItem(
            item_id="a", sentence="s1", emotion="sad", split="test",
            expert_ratings={"expert1": 5, "expert2": 6},
        ),
        EmotionItem(
            item_id="b", sentence="s2", emotion="sad", split="test",
            expert_ratings={"expert1": 3, "expert2": 4},
        ),
        EmotionItem(
            item_id="c", sentence="s3", emotion="sad", split="val",
            expert_ratings={"expert1": 7, "expert2": 7},
        ),
    ]

    result = run_baseline_agreement(items)
    assert "expert_expert" in result
    assert "expert_model" not in result
    assert "kappa" in result["expert_expert"]


def test_run_model_agreement():
    from src.pipeline.pipeline import run_model_agreement

    items = [
        EmotionItem(
            item_id="a", sentence="s1", emotion="sad", split="test",
            expert_ratings={"expert1": 5, "expert2": 6},
        ),
        EmotionItem(
            item_id="b", sentence="s2", emotion="sad", split="test",
            expert_ratings={"expert1": 3, "expert2": 4},
        ),
        EmotionItem(
            item_id="c", sentence="s3", emotion="sad", split="val",
            expert_ratings={"expert1": 7, "expert2": 7},
        ),
    ]
    model_preds = {"gpt_4o": [5, 3, 7]}

    result = run_model_agreement(items, model_preds)
    assert "expert_expert" not in result
    assert "expert_model" in result
    assert "gpt_4o" in result["expert_model"]
    assert "kappa" in result["expert_model"]["gpt_4o"]


def test_build_distributions_with_logprobs(make_emotion_item, make_generation_result):
    from src.pipeline.pipeline import build_distributions
    items = [make_emotion_item(item_id="a", split="test")]
    results = [make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0})]
    dists = build_distributions(items, results)
    assert len(dists) == 1
    assert abs(sum(dists[0]) - 1.0) < 1e-6
    assert dists[0][4] > dists[0][3]  # label 5 higher than label 4


def test_calibrate_per_objective(make_emotion_item, make_generation_result):
    """Each objective in config.objectives gets its own fitted tau and calibrated dists."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id="a", split="val", score=5), make_emotion_item(item_id="b", split="test", score=5)]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
    ]
    dists = [[0.1] * 10, [0.1] * 10]

    config = CalibrationConfig(
        objectives=["rps", "wasserstein_1"],
        target_types=["soft"],
    )
    per_objective, uncal_dists = calibrate_distributions(items, results, dists, config)
    assert "rps/soft" in per_objective
    assert "wasserstein_1/soft" in per_objective
    for obj_name in ["rps/soft", "wasserstein_1/soft"]:
        cal_dists, tau, calibrator = per_objective[obj_name]
        assert tau > 0
        assert calibrator is not None
        assert len(cal_dists) == 2
    assert len(uncal_dists) == 2


def test_build_distributions_without_logprobs(make_emotion_item, make_generation_result):
    from src.pipeline.pipeline import build_distributions
    items = [make_emotion_item(item_id="a", split="test")]
    results = [make_generation_result(parsed_label=5, raw_text="5")]
    dists = build_distributions(items, results)
    assert dists[0][4] == 1.0  # one-hot at label 5
    assert sum(dists[0]) == 1.0


def test_build_distributions_no_label(make_emotion_item, make_generation_result):
    from src.pipeline.pipeline import build_distributions
    items = [make_emotion_item(item_id="a", split="test")]
    result = make_generation_result(
        model_name="m", raw_text="??", parsed_label=None,
        parse_success=False,
    )
    dists = build_distributions(items, [result])
    assert sum(dists[0]) == 0.0  # all zeros


def test_calibrate_no_val_logprobs_returns_empty_objectives(make_emotion_item, make_generation_result):
    """When no val items have logprobs, per_objective is empty."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id="a", split="val"), make_emotion_item(item_id="b", split="test")]
    results = [make_generation_result(parsed_label=5, raw_text="5"), make_generation_result(parsed_label=5, raw_text="5")]  # no logprobs
    dists = [[0.0] * 10, [0.0] * 10]
    dists[0][4] = 1.0
    dists[1][4] = 1.0

    config = CalibrationConfig()
    per_objective, uncal_dists = calibrate_distributions(items, results, dists, config)
    assert per_objective == {}
    assert len(uncal_dists) == 2


def test_full_pipeline_flow(make_generation_result):
    """End-to-end: distributions → calibration → decode → agreement."""
    from src.pipeline.pipeline import (
        build_distributions, calibrate_distributions,
        decode_and_evaluate, run_baseline_agreement, run_model_agreement,
    )

    items = [
        EmotionItem(
            item_id=f"item_{i}", sentence=f"s{i}", emotion="test",
            split="val" if i < 3 else "test",
            expert_ratings={"e1": 3 + i, "e2": 4 + i},
        )
        for i in range(6)
    ]
    results = [
        make_generation_result(parsed_label=3 + i, raw_text=str(3 + i), label_logprobs={3 + i: -0.1, 4 + i: -2.0})
        for i in range(6)
    ]

    dists = build_distributions(items, results)
    assert len(dists) == 6

    config = CalibrationConfig(
        objectives=["rps", "wasserstein_1"],
        target_types=["soft"],
    )
    per_objective, uncal_dists = calibrate_distributions(
        items, results, dists, config,
    )
    assert "rps/soft" in per_objective
    assert "wasserstein_1/soft" in per_objective
    assert len(uncal_dists) == 6

    # Each objective has independent tau
    rps_tau = per_objective["rps/soft"][1]
    assert rps_tau > 0

    # Evaluate with first objective's calibrated dists
    cal_dists, tau, calibrator = per_objective["rps/soft"]
    per_decoder, predictions = decode_and_evaluate(
        items, cal_dists, tau, "test_emotion", "test_model",
    )
    assert "median" in per_decoder
    assert "mae" in per_decoder["median"]
    assert len(predictions) == 3  # test split only

    from src.evaluation.decoding import decode_median
    model_preds = {"test_model": [decode_median(d) for d in cal_dists]}
    baseline = run_baseline_agreement(items)
    model_agr = run_model_agreement(items, model_preds)
    assert "expert_expert" in baseline
    assert "expert_model" in model_agr


def test_calibrate_applies_temperature_to_onehot_items(monkeypatch, make_emotion_item, make_generation_result):
    """Items without logprobs (one-hot distributions) must also be temperature-scaled."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [
        make_emotion_item(item_id="v1", split="val", score=5),
        make_emotion_item(item_id="v2", split="val", score=6),
        make_emotion_item(item_id="t1", split="test", score=5),  # has logprobs
        make_emotion_item(item_id="t2", split="test", score=7),  # no logprobs — one-hot
    ]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
        make_generation_result(parsed_label=6, raw_text="6", label_logprobs={6: -0.1, 5: -2.0, 7: -2.0}),
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
        make_generation_result(parsed_label=7, raw_text="7"),  # no logprobs
    ]
    dists = [
        [0.1] * 10,
        [0.1] * 10,
        [0.1] * 10,
        [0.0] * 10,
    ]
    dists[3][6] = 1.0  # one-hot at label 7

    # Force tau > 1 so temperature scaling smooths rather than sharpens
    original_fit = TemperatureCalibrator.fit
    def mock_fit(self, logits, targets, **kwargs):
        original_fit(self, logits, targets, **kwargs)
        return 3.0
    monkeypatch.setattr(TemperatureCalibrator, "fit", mock_fit)

    config = CalibrationConfig(objectives=["rps"], target_types=["soft"])
    per_objective, uncal_dists = calibrate_distributions(items, results, dists, config)

    cal_dists, tau, calibrator = per_objective["rps/soft"]
    assert tau == 3.0
    # The one-hot item should no longer be one-hot after temperature scaling
    assert cal_dists[3][6] < 1.0, "One-hot item was not temperature-scaled"
    assert abs(sum(cal_dists[3]) - 1.0) < 1e-6, "Distribution must still sum to 1"


def test_decode_and_evaluate_with_metric_names(make_emotion_item):
    """decode_and_evaluate should respect metric_names filters."""
    from src.pipeline.pipeline import decode_and_evaluate

    items = [
        make_emotion_item(item_id="a", split="val", score=5),
        make_emotion_item(item_id="b", split="test", score=7),
        make_emotion_item(item_id="c", split="test", score=3),
    ]
    dists = [[0.1] * 10, [0.1] * 10, [0.1] * 10]
    dists[1][6] = 0.82
    dists[2][2] = 0.82

    per_decoder, predictions = decode_and_evaluate(
        items, dists, tau=1.5, emotion="sadness", model_name="test_model",
        performance_metric_names=["mae", "accuracy"],
        distribution_metric_names=["rps"],
    )
    metrics = per_decoder["median"]
    assert "mae" in metrics
    assert "accuracy" in metrics
    assert "rps" in metrics
    # Should NOT have metrics not requested
    assert "within_1" not in metrics
    assert "wasserstein_1" not in metrics


def test_calibration_uses_val_decoding_uses_test(make_emotion_item, make_generation_result):
    """Calibration must only use val items; decoding must only use test items."""
    from unittest.mock import patch
    from src.pipeline.pipeline import calibrate_distributions, decode_and_evaluate

    items = [
        make_emotion_item(item_id=f"v{i}", split="val", score=5) for i in range(3)
    ] + [
        make_emotion_item(item_id=f"t{i}", split="test", score=5) for i in range(3)
    ]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0})
        for _ in range(6)
    ]
    dists = [[0.1] * 10 for _ in range(6)]

    config = CalibrationConfig(objectives=["rps"], target_types=["soft"])

    # Track which item splits are used during calibration
    val_items_used = []
    original_fit = TemperatureCalibrator.fit
    def spy_fit(self, logits, targets, **kwargs):
        val_items_used.append(len(logits))
        return original_fit(self, logits, targets, **kwargs)

    with patch.object(TemperatureCalibrator, 'fit', spy_fit):
        per_objective, uncal_dists = calibrate_distributions(
            items, results, dists, config,
        )

    # Calibration should use exactly 3 items (the val split)
    assert val_items_used[0] == 3

    # Decoding should produce predictions for exactly 3 items (the test split)
    cal_dists, tau, _ = per_objective["rps/soft"]
    per_decoder, predictions = decode_and_evaluate(
        items, cal_dists, tau, "test", "model",
    )
    assert len(predictions) == 3
    for pred in predictions:
        assert pred["split"] == "test"


def test_objectives_fit_independent_taus(make_emotion_item, make_generation_result):
    """Each objective must get its own independently fitted tau."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id=f"v{i}", split="val", score=3 + i) for i in range(5)]
    items += [make_emotion_item(item_id=f"t{i}", split="test", score=3 + i) for i in range(3)]
    results = [
        make_generation_result(parsed_label=3 + i, raw_text=str(3 + i), label_logprobs={3 + i: -0.1, 4 + i: -2.0, 2 + i: -3.0})
        for i in range(8)
    ]
    dists = [[0.1] * 10 for _ in range(8)]

    config = CalibrationConfig(
        objectives=["rps", "wasserstein_1", "soft_nll"],
        target_types=["soft"],
    )
    per_objective, _ = calibrate_distributions(items, results, dists, config)
    assert len(per_objective) == 3
    for obj_name in ["rps/soft", "wasserstein_1/soft", "soft_nll/soft"]:
        assert obj_name in per_objective
        cal_dists, tau, calibrator = per_objective[obj_name]
        assert tau > 0
        assert calibrator is not None


def test_calibrate_hard_target_produces_separate_keys(make_emotion_item, make_generation_result):
    """Hard targets produce keys with /hard suffix alongside soft keys."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id="a", split="val", score=5), make_emotion_item(item_id="b", split="test", score=5)]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
    ]
    dists = [[0.1] * 10, [0.1] * 10]

    config = CalibrationConfig(
        objectives=["rps"],
        target_types=["soft", "hard"],
    )
    per_objective, _ = calibrate_distributions(items, results, dists, config)
    assert "rps/soft" in per_objective
    assert "rps/hard" in per_objective
    assert len(per_objective) == 2

    # Both should produce valid calibrated dists
    for key in ("rps/soft", "rps/hard"):
        cal_dists, tau, calibrator = per_objective[key]
        assert tau > 0
        assert len(cal_dists) == 2


def test_calibrate_hard_only(make_emotion_item, make_generation_result):
    """When target_types=['hard'], only hard keys are produced."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id="a", split="val", score=5), make_emotion_item(item_id="b", split="test", score=5)]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0, 6: -2.0}),
    ]
    dists = [[0.1] * 10, [0.1] * 10]

    config = CalibrationConfig(
        objectives=["rps"],
        target_types=["hard"],
    )
    per_objective, _ = calibrate_distributions(items, results, dists, config)
    assert "rps/hard" in per_objective
    assert "rps/soft" not in per_objective
    assert len(per_objective) == 1


def test_calibrate_passes_soft_nll_sigma(monkeypatch, make_emotion_item, make_generation_result):
    """soft_nll_sigma from CalibrationConfig must reach the loss function."""
    from src.pipeline.pipeline import calibrate_distributions

    captured = {}
    from src.evaluation.losses import soft_nll_loss as original_soft_nll
    def spy_loss(p, q, sigma=1.0, eps=1e-10):
        captured["sigma"] = sigma
        return original_soft_nll(p, q, sigma=sigma, eps=eps)

    from src.evaluation.losses import LOSS_FUNCTIONS
    monkeypatch.setitem(LOSS_FUNCTIONS, "soft_nll", spy_loss)

    items = [
        make_emotion_item(item_id=f"v{i}", split="val", score=3 + i) for i in range(3)
    ] + [
        make_emotion_item(item_id=f"t{i}", split="test", score=3 + i) for i in range(2)
    ]
    results = [
        make_generation_result(parsed_label=3 + i, raw_text=str(3 + i),
                               label_logprobs={3 + i: -0.1, 4 + i: -2.0})
        for i in range(5)
    ]
    dists = [[0.1] * 10 for _ in range(5)]

    config = CalibrationConfig(objectives=["soft_nll"], soft_nll_sigma=2.5)
    calibrate_distributions(items, results, dists, config)
    assert captured["sigma"] == 2.5


def test_decode_and_evaluate(make_emotion_item):
    from src.pipeline.pipeline import decode_and_evaluate
    items = [
        make_emotion_item(item_id="a", split="val", score=5),
        make_emotion_item(item_id="b", split="test", score=7),
        make_emotion_item(item_id="c", split="test", score=3),
    ]
    # Perfect one-hot distributions matching expert targets
    dists = [
        [0.0] * 10,
        [0.0] * 10,
        [0.0] * 10,
    ]
    dists[1][6] = 1.0  # label 7
    dists[2][2] = 1.0  # label 3

    per_decoder, predictions = decode_and_evaluate(
        items, dists, tau=1.0, emotion="sadness", model_name="test_model",
    )
    metrics = per_decoder["median"]
    assert metrics["mae"] == 0.0
    assert metrics["accuracy"] == 1.0
    assert metrics["tau"] == 1.0
    assert "rps" in metrics
    assert len(predictions) == 2  # only test items
    assert predictions[0]["model"] == "test_model"
    assert predictions[0]["emotion"] == "sadness"


def test_run_model_agreement_filters_none_predictions():
    """run_model_agreement must filter out None values from greedy predictions."""
    from src.pipeline.pipeline import run_model_agreement

    items = [
        EmotionItem(
            item_id="a", sentence="s1", emotion="sad", split="val",
            expert_ratings={"expert1": 5, "expert2": 6},
        ),
        EmotionItem(
            item_id="b", sentence="s2", emotion="sad", split="test",
            expert_ratings={"expert1": 3, "expert2": 4},
        ),
        EmotionItem(
            item_id="c", sentence="s3", emotion="sad", split="test",
            expert_ratings={"expert1": 7, "expert2": 7},
        ),
    ]
    # Greedy predictions with None for val item and one test item
    model_preds = {
        "gpt_4o": [None, 3, None],  # None for val and one test item
    }

    # Should not crash — None values must be filtered
    result = run_model_agreement(items, model_preds)
    assert "expert_model" in result
    assert "kappa" in result["expert_model"]["gpt_4o"]

    # All test predictions None → agreement disabled
    result_all_none = run_model_agreement(items, {"gpt_4o": [None, None, None]})
    assert result_all_none == {}

    # Two models with non-overlapping valid items → intersection empty
    result_disjoint = run_model_agreement(items, {
        "model_a": [None, 3, None],
        "model_b": [None, None, 7],
    })
    assert result_disjoint == {}


def test_decode_and_evaluate_confidence_filter(make_emotion_item):
    """Only requested confidence metrics appear in output."""
    from src.pipeline.pipeline import decode_and_evaluate
    items = [
        make_emotion_item(item_id="a", split="val", score=5),
        make_emotion_item(item_id="b", split="test", score=7),
    ]
    dists = [[0.0] * 10, [0.0] * 10]
    dists[1][6] = 1.0

    per_decoder, _ = decode_and_evaluate(
        items, dists, tau=1.0, emotion="s", model_name="m",
        confidence_metric_names=["top_prob"],
    )
    metrics = per_decoder["median"]
    assert "top_prob" in metrics
    assert "within_1_prob" not in metrics
    assert "ordinal_variance" not in metrics
    assert "interval_width_80" not in metrics


def test_decode_and_evaluate_multiple_decoders(make_emotion_item):
    """With decoders=[median, mode], should return metrics for each."""
    from src.pipeline.pipeline import decode_and_evaluate
    items = [
        make_emotion_item(item_id="a", split="val", score=5),
        make_emotion_item(item_id="b", split="test", score=7),
        make_emotion_item(item_id="c", split="test", score=3),
    ]
    dists = [[0.0] * 10, [0.0] * 10, [0.0] * 10]
    dists[1][6] = 1.0  # label 7
    dists[2][2] = 1.0  # label 3

    per_decoder, predictions = decode_and_evaluate(
        items, dists, tau=1.0, emotion="sadness", model_name="test_model",
        decoders=["median", "mode"],
    )
    assert "median" in per_decoder
    assert "mode" in per_decoder
    # For one-hot dists, median and mode should give same results
    assert per_decoder["median"]["mae"] == per_decoder["mode"]["mae"]
    # Distribution metrics should be identical
    assert per_decoder["median"]["rps"] == per_decoder["mode"]["rps"]
    # Predictions should only appear once (not duplicated per decoder)
    assert len(predictions) == 2


# ---------------------------------------------------------------------------
# Multi-method calibration
# ---------------------------------------------------------------------------

def test_calibrate_multiple_methods(make_emotion_item, make_generation_result):
    """With methods=[temperature, vector_scaling], each method × objective gets an entry."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id=f"v{i}", split="val", score=3 + i) for i in range(5)]
    items += [make_emotion_item(item_id=f"t{i}", split="test", score=3 + i) for i in range(3)]
    results = [
        make_generation_result(parsed_label=3 + i, raw_text=str(3 + i),
                               label_logprobs={3 + i: -0.1, 4 + i: -2.0, 2 + i: -3.0})
        for i in range(8)
    ]
    dists = [[0.1] * 10 for _ in range(8)]

    config = CalibrationConfig(
        methods=["temperature", "vector_scaling"],
        objectives=["rps"],
        target_types=["soft"],
    )
    per_result, uncal_dists = calibrate_distributions(items, results, dists, config)
    assert "temperature/rps/soft" in per_result
    assert "vector_scaling/rps/soft" in per_result
    assert len(uncal_dists) == 8


def test_calibrate_scalar_binning(make_emotion_item, make_generation_result):
    """Scalar binning method produces valid calibrated distributions."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id=f"v{i}", split="val", score=3 + i) for i in range(5)]
    items += [make_emotion_item(item_id=f"t{i}", split="test", score=3 + i) for i in range(3)]
    results = [
        make_generation_result(parsed_label=3 + i, raw_text=str(3 + i),
                               label_logprobs={3 + i: -0.1, 4 + i: -2.0, 2 + i: -3.0})
        for i in range(8)
    ]
    dists = [[0.1] * 10 for _ in range(8)]

    config = CalibrationConfig(
        methods=["scalar_binning"],
        objectives=["rps"],
        scalar_binning_n_bins=5,
        target_types=["soft"],
    )
    per_result, _ = calibrate_distributions(items, results, dists, config)
    assert "scalar_binning/rps/soft" in per_result
    cal_dists, _, calibrator = per_result["scalar_binning/rps/soft"]
    # All distributions should sum to ~1
    for d in cal_dists:
        assert abs(sum(d) - 1.0) < 1e-6


def test_evaluate_model_appends_learning_mode_to_keys(make_emotion_item, make_generation_result):
    """Learning mode suffix should appear in model_rows keys."""
    from src.pipeline.pipeline import evaluate_model
    from src.data.schemas import ExperimentConfig, CalibrationConfig

    items = [
        make_emotion_item(item_id=f"v{i}", split="val", score=5) for i in range(3)
    ] + [
        make_emotion_item(item_id=f"t{i}", split="test", score=5) for i in range(3)
    ]
    results = [
        make_generation_result(parsed_label=5, raw_text="5", label_logprobs={5: -0.1, 4: -2.0})
        for _ in range(6)
    ]

    config = ExperimentConfig(
        experiment_name="test_exp",
        calibration=CalibrationConfig(
            objectives=["rps"], target_types=["soft"],
        ),
    )
    model_rows, predictions, per_label = evaluate_model(
        items, results, config, "test", "model_a",
        learning_mode="zero",
    )
    # All keys should end with /zero
    for key in model_rows:
        assert key.endswith("/zero"), f"Key {key} missing /zero suffix"
    # per_label_preds keys should also end with /zero
    for key in per_label:
        assert key.endswith("/zero"), f"per_label key {key} missing /zero suffix"
    # predictions should have learning_mode field, NOT in calibration_objective
    for pred in predictions:
        assert pred.get("learning_mode") == "zero"
        assert "/zero" not in pred.get("calibration_objective", "")


def test_calibrate_single_method_uses_plain_objective_key(make_emotion_item, make_generation_result):
    """With only one method (temperature), keys omit method prefix but include target type."""
    from src.pipeline.pipeline import calibrate_distributions

    items = [make_emotion_item(item_id=f"v{i}", split="val", score=3 + i) for i in range(3)]
    items += [make_emotion_item(item_id=f"t{i}", split="test", score=3 + i) for i in range(2)]
    results = [
        make_generation_result(parsed_label=3 + i, raw_text=str(3 + i),
                               label_logprobs={3 + i: -0.1, 4 + i: -2.0})
        for i in range(5)
    ]
    dists = [[0.1] * 10 for _ in range(5)]

    config = CalibrationConfig(
        methods=["temperature"],
        objectives=["rps", "wasserstein_1"],
        target_types=["soft"],
    )
    per_result, _ = calibrate_distributions(items, results, dists, config)
    # Single method: keys use plain objective (no method prefix) + target type
    assert "rps/soft" in per_result
    assert "wasserstein_1/soft" in per_result
    assert "temperature/rps/soft" not in per_result

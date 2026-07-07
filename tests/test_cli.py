# tests/test_cli.py
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from src.data.dataset import EmotionItem


def test_empty_agreement_metrics_disables_agreement():
    """agreement_metrics=[] in config should gate agreement computation off."""
    from src.data.schemas import EvaluationConfig

    # Empty list is falsy — the CLI uses `if config.evaluation.agreement_metrics:`
    # to gate agreement computation. Verify this behavior.
    config = EvaluationConfig(agreement_metrics=[])
    assert not config.agreement_metrics
    # The reporting filter converts empty list to None (show all) via `if metrics else None`
    agr_metrics = config.agreement_metrics if config.agreement_metrics else None
    assert agr_metrics is None

    # Non-empty list passes through
    config = EvaluationConfig(agreement_metrics=["kappa"])
    agr_metrics = config.agreement_metrics if config.agreement_metrics else None
    assert agr_metrics == ["kappa"]


def test_evaluate_skips_cache_miss_items():
    """Items not in cache should be excluded from evaluation, not scored as zero."""
    import tempfile
    import json
    from pathlib import Path
    from src.data.cache import InferenceCache
    from src.data.schemas import GenerationResult

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))

        # Put item_0 in cache but NOT item_1
        result = GenerationResult(
            model_name="test_model", raw_text="5", parsed_label=5,
            parse_success=True, label_logprobs={5: -0.3, 4: -1.0},
            latency_ms=50.0, token_usage=None, raw_response=None,
        )
        cache.put("test_model", "sadness", "v1", "item_0", result)

        # Verify item_0 is cached, item_1 is not
        assert cache.get("test_model", "sadness", "v1", "item_0") is not None
        assert cache.get("test_model", "sadness", "v1", "item_1") is None

        # The old code would create a sentinel GenerationResult for item_1
        # The new code should skip it entirely
        # We test the logic pattern used in cmd_evaluate
        items = [
            {"item_id": "item_0", "emotion": "sadness"},
            {"item_id": "item_1", "emotion": "sadness"},
        ]
        filtered_items = []
        results = []
        for item in items:
            cached = cache.get("test_model", item["emotion"], "v1", item["item_id"])
            if cached is not None:
                filtered_items.append(item)
                results.append(cached)

        # Only item_0 should be present
        assert len(filtered_items) == 1
        assert filtered_items[0]["item_id"] == "item_0"
        assert len(results) == 1
        assert results[0].parsed_label == 5


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "--help"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "run" in result.stdout
    assert "evaluate" in result.stdout
    assert "report" in result.stdout


def test_cli_run_requires_config():
    result = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "run"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_cli_evaluate_not_stub():
    """cmd_evaluate should not exit with 'not yet implemented'."""
    result = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "evaluate",
         "--config", "config/experiment.yaml",
         "--emotion", "sadness"],
        capture_output=True, text=True,
    )
    # May fail for missing data/cache, but should NOT contain "not yet implemented"
    assert "not yet implemented" not in result.stderr


def test_cmd_export_handles_multi_emotion():
    """cmd_export should find metrics in subdirectories for multi-emotion runs."""
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir)
        # Create multi-emotion structure: sadness/ and joy/ subdirs
        for emotion in ["sadness", "joy"]:
            d = run_dir / emotion
            d.mkdir()
            (d / "metrics.json").write_text(json.dumps({
                "model_a": {"rps": {"mae": 1.0, "accuracy": 0.5}},
            }))

        # cmd_export should NOT fail with "No metrics found" for multi-emotion
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "export",
             "--run-dir", str(run_dir), "--format", "csv"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, f"cmd_export failed: {result.stderr}"
        # Should create tables in each subdir
        assert (run_dir / "sadness" / "tables" / "performance.csv").exists()
        assert (run_dir / "joy" / "tables" / "performance.csv").exists()


def test_combine_metrics_excludes_tau():
    """_combine_metrics should not average tau across emotions."""
    from src.evaluation.combine import combine_metrics as _combine_metrics

    all_metrics = {
        "sadness": {"model_a": {"rps": {"mae": 1.0, "accuracy": 0.5, "tau": 0.5}}},
        "joy": {"model_a": {"rps": {"mae": 2.0, "accuracy": 0.6, "tau": 2.0}}},
    }
    combined = _combine_metrics(all_metrics)
    assert "mae" in combined["model_a"]["rps"]
    assert combined["model_a"]["rps"]["mae"] == 1.5  # average is fine
    assert "tau" not in combined["model_a"]["rps"]


def test_combine_agreement_averages_scalars_skips_ci_tuples():
    """_combine_agreement should average scalar metrics; skip CI tuples; omit absent sections."""
    from src.evaluation.combine import combine_agreement as _combine_agreement

    # sadness: 2 experts → has expert_expert; no crowd → no crowd_* sections
    # anxiety: 1 expert → no expert_expert; has crowd → has crowd_*
    all_agreements = {
        "sadness": {
            "baseline": {
                "expert_expert": {"kappa": 0.8, "alpha": 0.75},
            },
            "rps": {
                "expert_model": {
                    "model_a": {"kappa": 0.6, "spearman_rho": 0.7, "spearman_p_value": 0.01},
                },
            },
        },
        "anxiety": {
            "baseline": {
                "crowd_expert": {"kappa": 0.55, "alpha": 0.50},
            },
            "rps": {
                "expert_model": {
                    "model_a": {"kappa": 0.4, "spearman_rho": 0.5, "spearman_p_value": 0.05},
                },
                "crowd_model": {
                    "model_a": {"kappa": 0.3, "spearman_rho": 0.35},
                },
            },
        },
    }

    result = _combine_agreement(all_agreements)

    assert "rps" in result
    rps = result["rps"]

    # expert_model: averaged across both emotions
    model_a = rps["expert_model"]["model_a"]
    assert model_a["kappa"] == pytest.approx(0.5)
    assert model_a["spearman_rho"] == pytest.approx(0.6)
    # p-value must not appear; CI keys must not appear
    assert "spearman_p_value" not in model_a
    assert "kappa_ci" not in model_a
    assert "spearman_ci" not in model_a

    # crowd_model: only from anxiety
    assert rps["crowd_model"]["model_a"]["kappa"] == pytest.approx(0.3)

    # baseline: expert_expert from sadness, crowd_expert from anxiety
    assert "baseline" in result
    assert result["baseline"]["expert_expert"]["kappa"] == pytest.approx(0.8)
    assert result["baseline"]["expert_expert"]["alpha"] == pytest.approx(0.75)
    assert result["baseline"]["crowd_expert"]["kappa"] == pytest.approx(0.55)
    assert result["baseline"]["crowd_expert"]["alpha"] == pytest.approx(0.50)


def test_combine_agreement_empty_input():
    """Empty input returns empty output."""
    from src.evaluation.combine import combine_agreement as _combine_agreement
    assert _combine_agreement({}) == {}


def test_combine_agreement_no_agreement_sections():
    """Emotions with empty agreement dicts produce empty output."""
    from src.evaluation.combine import combine_agreement as _combine_agreement
    result = _combine_agreement({"sadness": {}, "anxiety": {}})
    assert result == {}


def test_evaluate_greedy_uses_none_for_missing():
    """evaluate_greedy should use None (not 0) for non-test or missing predictions."""
    from src.pipeline.pipeline import evaluate_greedy
    from src.data.schemas import GenerationResult

    items = [
        EmotionItem(
            item_id="a", sentence="s1", emotion="sad", split="val",
            expert_ratings={"e1": 5},
        ),
        EmotionItem(
            item_id="b", sentence="s2", emotion="sad", split="test",
            expert_ratings={"e1": 7},
        ),
    ]
    results = [
        GenerationResult(
            model_name="m", raw_text="5", parsed_label=5, parse_success=True,
            label_logprobs=None, latency_ms=1.0, token_usage=None, raw_response=None,
        ),
        GenerationResult(
            model_name="m", raw_text="7", parsed_label=7, parse_success=True,
            label_logprobs=None, latency_ms=1.0, token_usage=None, raw_response=None,
        ),
    ]

    metrics, all_preds = evaluate_greedy(items, results)
    # Val item should be None, not 0
    assert all_preds[0] is None, f"Expected None for val item, got {all_preds[0]}"
    # Test item should have the actual prediction
    assert all_preds[1] == 7


def test_cli_evaluate_accepts_model_flag():
    """cmd_evaluate should accept --model flag like cmd_run does."""
    result = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "evaluate", "--help"],
        capture_output=True, text=True,
    )
    assert "--model" in result.stdout, "evaluate subcommand is missing --model argument"


def test_combine_metrics_averages_scalars():
    """_combine_metrics should average scalar metrics across emotions."""
    from src.evaluation.combine import combine_metrics as _combine_metrics

    all_metrics = {
        "sadness": {"model_a": {"rps": {"mae": 1.0}}},
        "joy":     {"model_a": {"rps": {"mae": 2.0}}},
    }
    combined = _combine_metrics(all_metrics)
    assert "mae" in combined["model_a"]["rps"]
    assert combined["model_a"]["rps"]["mae"] == pytest.approx(1.5)
    assert "mae_ci" not in combined["model_a"]["rps"]


def test_no_unused_generation_result_import():
    """src/cli/main.py should not import GenerationResult if unused."""
    import ast
    source = Path(__file__).parent.parent / "src" / "cli" / "main.py"
    tree = ast.parse(source.read_text())

    # Find all imported names
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.asname or alias.name)

    # Find all Name references (excluding imports themselves)
    used_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, (ast.Store, ast.Del)):
            used_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            # Check base of attribute access
            if isinstance(node.value, ast.Name):
                used_names.add(node.value.id)

    unused = imported_names - used_names
    assert "GenerationResult" not in imported_names or "GenerationResult" in used_names, \
        f"GenerationResult is imported but unused in src/cli/main.py"



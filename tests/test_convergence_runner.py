import numpy as np
import pytest
from dataclasses import dataclass, field


def _make_items(n=20, seed=42):
    """Create synthetic EmotionItems with val/test splits and expert ratings."""
    from src.data.dataset import EmotionItem
    rng = np.random.RandomState(seed)
    items = []
    for i in range(n):
        ratings = {f"e{j}": int(rng.randint(1, 11)) for j in range(3)}
        items.append(EmotionItem(
            item_id=f"item_{i:03d}",
            sentence=f"Sentence {i}",
            emotion="sadness",
            split="val" if i < n // 2 else "test",
            label_min=1,
            label_max=10,
            expert_ratings=ratings,
        ))
    return items


def _make_logprobs_results(items, seed=42):
    """Create GenerationResult objects with synthetic logprobs."""
    from src.data.schemas import GenerationResult
    rng = np.random.RandomState(seed)
    results = []
    for item in items:
        K = item.label_k
        probs = rng.dirichlet(np.ones(K))
        # Convert to log-probs dict
        label_logprobs = {
            item.label_min + k: float(np.log(probs[k] + 1e-10))
            for k in range(K) if probs[k] > 0.01
        }
        results.append(GenerationResult(
            model_name="test_model",
            raw_text=str(np.argmax(probs) + item.label_min),
            parsed_label=int(np.argmax(probs) + item.label_min),
            parse_success=True,
            label_logprobs=label_logprobs,
            latency_ms=100.0,
            token_usage=None,
            raw_response=None,
        ))
    return results


def test_run_convergence_returns_list_of_results():
    from src.experiments.convergence_runner import run_convergence_experiment, ConvergenceResult
    from src.data.schemas import CalibrationConfig
    items = _make_items(20)
    results = _make_logprobs_results(items)
    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    out = run_convergence_experiment(
        items, results, config, n_values=[5, 10], n_trials=2, seed=42,
    )
    assert isinstance(out, list)
    assert len(out) > 0
    assert all(isinstance(r, ConvergenceResult) for r in out)


def test_convergence_result_has_required_fields():
    from src.experiments.convergence_runner import run_convergence_experiment, ConvergenceResult
    from src.data.schemas import CalibrationConfig
    items = _make_items(20)
    results = _make_logprobs_results(items)
    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    out = run_convergence_experiment(
        items, results, config, n_values=[10], n_trials=1, seed=42,
    )
    r = out[0]
    assert hasattr(r, 'model')
    assert hasattr(r, 'emotion')
    assert hasattr(r, 'n')
    assert hasattr(r, 'trial')
    assert hasattr(r, 'method')
    assert hasattr(r, 'rps')
    assert hasattr(r, 'wasserstein_1')


def test_convergence_uncalibrated_method_present():
    from src.experiments.convergence_runner import run_convergence_experiment
    from src.data.schemas import CalibrationConfig
    items = _make_items(20)
    results = _make_logprobs_results(items)
    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    out = run_convergence_experiment(
        items, results, config, n_values=[10], n_trials=1, seed=42,
    )
    methods = {r.method for r in out}
    assert "uncalibrated" in methods


def test_convergence_n_trials_correct_count():
    from src.experiments.convergence_runner import run_convergence_experiment
    from src.data.schemas import CalibrationConfig
    items = _make_items(20)
    results = _make_logprobs_results(items)
    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    n_trials = 3
    out = run_convergence_experiment(
        items, results, config, n_values=[10], n_trials=n_trials, seed=42,
    )
    # For each trial, we should have uncalibrated + each calibration key
    trials_per_method = {}
    for r in out:
        trials_per_method.setdefault(r.method, set()).add(r.trial)
    for method, trial_set in trials_per_method.items():
        assert len(trial_set) == n_trials


def test_convergence_metrics_degrade_with_small_n():
    """Mean RPS at N=5 should generally be worse than at N=100."""
    from src.experiments.convergence_runner import run_convergence_experiment
    from src.data.schemas import CalibrationConfig
    items = _make_items(30)
    results = _make_logprobs_results(items)
    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    out = run_convergence_experiment(
        items, results, config, n_values=[5, 100], n_trials=10, seed=42,
    )
    # Get uncalibrated RPS at N=5 vs N=100
    rps_5 = [r.rps for r in out if r.method == "uncalibrated" and r.n == 5]
    rps_100 = [r.rps for r in out if r.method == "uncalibrated" and r.n == 100]
    assert len(rps_5) > 0 and len(rps_100) > 0
    # Mean RPS should be worse (higher) with fewer samples
    assert np.mean(rps_5) > np.mean(rps_100)


def test_convergence_writes_jsonl(tmp_path):
    from src.experiments.convergence_runner import run_convergence_experiment, save_convergence_results
    from src.data.schemas import CalibrationConfig
    import json
    items = _make_items(20)
    results = _make_logprobs_results(items)
    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    out = run_convergence_experiment(
        items, results, config, n_values=[10], n_trials=2, seed=42,
    )
    outfile = tmp_path / "convergence.jsonl"
    save_convergence_results(out, outfile)
    assert outfile.exists()
    lines = outfile.read_text().strip().split("\n")
    assert len(lines) == len(out)
    parsed = json.loads(lines[0])
    assert "model" in parsed
    assert "rps" in parsed

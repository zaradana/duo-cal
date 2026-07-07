import numpy as np
import pytest


def _make_items(n=20, seed=42):
    from src.data.dataset import EmotionItem
    rng = np.random.RandomState(seed)
    items = []
    for i in range(n):
        ratings = {f"e{j}": int(rng.randint(1, 11)) for j in range(3)}
        items.append(EmotionItem(
            item_id=f"item_{i:03d}", sentence=f"Sentence {i}",
            emotion="sadness", split="val" if i < n // 2 else "test",
            label_min=1, label_max=10, expert_ratings=ratings,
        ))
    return items


def _make_logprobs_results(items, seed=42):
    from src.data.schemas import GenerationResult
    rng = np.random.RandomState(seed)
    results = []
    for item in items:
        K = item.label_k
        probs = rng.dirichlet(np.ones(K))
        label_logprobs = {
            item.label_min + k: float(np.log(probs[k] + 1e-10))
            for k in range(K) if probs[k] > 0.01
        }
        results.append(GenerationResult(
            model_name="test_model", raw_text=str(np.argmax(probs) + item.label_min),
            parsed_label=int(np.argmax(probs) + item.label_min), parse_success=True,
            label_logprobs=label_logprobs, latency_ms=100.0,
            token_usage=None, raw_response=None,
        ))
    return results


def test_run_alpha_sweep_returns_results():
    from src.experiments.alpha_sweep import run_alpha_sweep, AlphaSweepResult
    items = _make_items(20)
    results = _make_logprobs_results(items)
    out = run_alpha_sweep(items, results, alpha_values=[0.0, 0.5, 1.0])
    assert len(out) == 3
    assert all(isinstance(r, AlphaSweepResult) for r in out)


def test_alpha_sweep_has_required_fields():
    from src.experiments.alpha_sweep import run_alpha_sweep
    items = _make_items(20)
    results = _make_logprobs_results(items)
    out = run_alpha_sweep(items, results, alpha_values=[0.2])
    r = out[0]
    assert hasattr(r, 'alpha')
    assert hasattr(r, 'rps')
    assert hasattr(r, 'wasserstein_1')
    assert hasattr(r, 'n_unique_modes')
    assert hasattr(r, 'mean_top_prob')
    assert r.alpha == 0.2


def test_alpha_sweep_alpha_zero_is_pure_rps():
    from src.experiments.alpha_sweep import run_alpha_sweep
    items = _make_items(20)
    results = _make_logprobs_results(items)
    out = run_alpha_sweep(items, results, alpha_values=[0.0])
    assert out[0].alpha == 0.0
    assert out[0].rps > 0


def test_alpha_sweep_alpha_one_is_pure_ce():
    from src.experiments.alpha_sweep import run_alpha_sweep
    items = _make_items(20)
    results = _make_logprobs_results(items)
    out = run_alpha_sweep(items, results, alpha_values=[1.0])
    assert out[0].alpha == 1.0
    assert out[0].rps > 0


def test_alpha_sweep_saves_jsonl(tmp_path):
    from src.experiments.alpha_sweep import run_alpha_sweep, save_alpha_sweep_results
    import json
    items = _make_items(20)
    results = _make_logprobs_results(items)
    out = run_alpha_sweep(items, results, alpha_values=[0.0, 1.0])
    path = tmp_path / "sweep.jsonl"
    save_alpha_sweep_results(out, path)
    assert path.exists()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 2
    parsed = json.loads(lines[0])
    assert "alpha" in parsed
    assert "rps" in parsed


def test_plot_alpha_sweep_returns_figure():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from src.figures.alpha_sweep import plot_alpha_sweep
    data = {"test": {0.0: (0.8, 0.05), 0.2: (0.5, 0.03), 1.0: (0.55, 0.04)}}
    fig = plot_alpha_sweep(data)
    assert isinstance(fig, Figure)


def test_plot_alpha_sweep_diversity_returns_figure():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from src.figures.alpha_sweep import plot_alpha_sweep_diversity
    data = {"test": {0.0: (1.0, 0.0), 0.2: (5.0, 0.0), 1.0: (6.0, 0.0)}}
    fig = plot_alpha_sweep_diversity(data)
    assert isinstance(fig, Figure)


def test_alpha_sweep_uncalibrated_rps_uses_hard_targets():
    from src.data.dataset import EmotionItem
    from src.data.schemas import GenerationResult
    from src.experiments.alpha_sweep import run_alpha_sweep

    items = [
        EmotionItem(
            item_id="item_000", sentence="A", emotion="sadness", split="val",
            label_min=1, label_max=10, expert_ratings={"e1": 5, "e2": 5, "e3": 7},
        ),
        EmotionItem(
            item_id="item_001", sentence="B", emotion="sadness", split="val",
            label_min=1, label_max=10, expert_ratings={"e1": 4, "e2": 4, "e3": 6},
        ),
        EmotionItem(
            item_id="item_002", sentence="C", emotion="sadness", split="test",
            label_min=1, label_max=10, expert_ratings={"e1": 5, "e2": 5, "e3": 7},
        ),
        EmotionItem(
            item_id="item_003", sentence="D", emotion="sadness", split="test",
            label_min=1, label_max=10, expert_ratings={"e1": 4, "e2": 4, "e3": 6},
        ),
    ]

    results = [
        GenerationResult(
            model_name="test_model",
            raw_text="5",
            parsed_label=5,
            parse_success=True,
            label_logprobs={5: 0.0},
            latency_ms=100.0,
            token_usage=None,
            raw_response=None,
        ),
        GenerationResult(
            model_name="test_model",
            raw_text="4",
            parsed_label=4,
            parse_success=True,
            label_logprobs={4: 0.0},
            latency_ms=100.0,
            token_usage=None,
            raw_response=None,
        ),
        GenerationResult(
            model_name="test_model",
            raw_text="5",
            parsed_label=5,
            parse_success=True,
            label_logprobs={5: 0.0},
            latency_ms=100.0,
            token_usage=None,
            raw_response=None,
        ),
        GenerationResult(
            model_name="test_model",
            raw_text="4",
            parsed_label=4,
            parse_success=True,
            label_logprobs={4: 0.0},
            latency_ms=100.0,
            token_usage=None,
            raw_response=None,
        ),
    ]

    out = run_alpha_sweep(items, results, alpha_values=[0.0])
    assert out[0].uncalibrated_rps == pytest.approx(0.0)

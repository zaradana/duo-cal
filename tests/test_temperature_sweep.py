import numpy as np
import pytest


def test_build_empirical_from_samples():
    """Build empirical distribution from parsed labels."""
    from src.experiments.temperature_sweep import build_empirical_from_samples
    from src.data.schemas import GenerationResult
    samples = [
        GenerationResult(model_name="m", raw_text="3", parsed_label=3,
                        parse_success=True, label_logprobs=None,
                        latency_ms=100, token_usage=None, raw_response=None),
        GenerationResult(model_name="m", raw_text="3", parsed_label=3,
                        parse_success=True, label_logprobs=None,
                        latency_ms=100, token_usage=None, raw_response=None),
        GenerationResult(model_name="m", raw_text="5", parsed_label=5,
                        parse_success=True, label_logprobs=None,
                        latency_ms=100, token_usage=None, raw_response=None),
    ]
    dist = build_empirical_from_samples(samples, label_min=1, label_max=10)
    assert len(dist) == 10
    assert abs(sum(dist) - 1.0) < 1e-10
    assert dist[2] == pytest.approx(2/3)  # label 3 → index 2
    assert dist[4] == pytest.approx(1/3)  # label 5 → index 4


def test_build_empirical_empty_samples():
    from src.experiments.temperature_sweep import build_empirical_from_samples
    dist = build_empirical_from_samples([], label_min=1, label_max=10)
    assert len(dist) == 10
    assert all(d == 0.0 for d in dist)


def test_build_empirical_skips_parse_failures():
    from src.experiments.temperature_sweep import build_empirical_from_samples
    from src.data.schemas import GenerationResult
    samples = [
        GenerationResult(model_name="m", raw_text="abc", parsed_label=None,
                        parse_success=False, label_logprobs=None,
                        latency_ms=100, token_usage=None, raw_response=None),
        GenerationResult(model_name="m", raw_text="5", parsed_label=5,
                        parse_success=True, label_logprobs=None,
                        latency_ms=100, token_usage=None, raw_response=None),
    ]
    dist = build_empirical_from_samples(samples, label_min=1, label_max=10)
    assert dist[4] == 1.0  # only successful parse counts


def test_filter_temperatures_for_model():
    from src.experiments.temperature_sweep import filter_temperatures_for_model
    temps = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    # No cap
    assert filter_temperatures_for_model(temps, max_temperature=None) == temps
    # Cap at 1.0
    assert filter_temperatures_for_model(temps, max_temperature=1.0) == [0.3, 0.5, 0.7, 1.0]
    # Cap at 0.5
    assert filter_temperatures_for_model(temps, max_temperature=0.5) == [0.3, 0.5]


def test_collect_samples_at_temperature_basic():
    """collect_samples_at_temperature collects N samples and returns empirical dists."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from src.experiments.temperature_sweep import collect_samples_at_temperature
    from src.data.schemas import GenerationResult, InferenceConfig
    from src.data.dataset import EmotionItem
    from src.data.cache import InferenceCache
    import tempfile
    from pathlib import Path
    import numpy as np

    items = [
        EmotionItem(item_id="item_0", sentence="test", emotion="sadness",
                    split="test", label_min=1, label_max=10,
                    expert_ratings={"e1": 5}),
    ]

    # Mock adapter that returns parsed labels
    adapter = MagicMock()
    adapter.name = "test_model"
    adapter.rpm = None

    call_count = 0
    async def mock_generate(prompt, label_space, config):
        nonlocal call_count
        call_count += 1
        label = np.random.choice(label_space)
        return GenerationResult(
            model_name="test_model", raw_text=str(label),
            parsed_label=label, parse_success=True,
            label_logprobs=None, latency_ms=10.0,
            token_usage=None, raw_response=None,
        )
    adapter.generate = mock_generate

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        config = InferenceConfig()

        results = asyncio.run(collect_samples_at_temperature(
            adapter=adapter,
            items=items,
            cache=cache,
            temperature=0.7,
            n_samples=5,
            config=config,
            prompt_template_path=Path("prompts/ordinal_v1.txt"),
        ))

        assert len(results) == 1  # one result per item
        assert isinstance(results[0], list)  # empirical distribution
        assert len(results[0]) == 10  # K=10
        assert abs(sum(results[0]) - 1.0) < 1e-10 or sum(results[0]) == 0.0
        # Cache should have 5 samples
        assert cache.count_samples_at_temperature("test_model", "sadness", "v1", "item_0", 0.7) == 5


def test_collect_samples_resumes_from_cache():
    """If cache already has some samples, collect only the remaining."""
    import asyncio
    from unittest.mock import MagicMock
    from src.experiments.temperature_sweep import collect_samples_at_temperature
    from src.data.schemas import GenerationResult, InferenceConfig
    from src.data.dataset import EmotionItem
    from src.data.cache import InferenceCache
    import tempfile
    from pathlib import Path

    items = [
        EmotionItem(item_id="item_0", sentence="test", emotion="sadness",
                    split="test", label_min=1, label_max=10,
                    expert_ratings={"e1": 5}),
    ]

    adapter = MagicMock()
    adapter.name = "test_model"
    adapter.rpm = None

    api_calls = 0
    async def mock_generate(prompt, label_space, config):
        nonlocal api_calls
        api_calls += 1
        return GenerationResult(
            model_name="test_model", raw_text="5",
            parsed_label=5, parse_success=True,
            label_logprobs=None, latency_ms=10.0,
            token_usage=None, raw_response=None,
        )
    adapter.generate = mock_generate

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        config = InferenceConfig()

        # Pre-populate cache with 3 samples
        for i in range(3):
            r = GenerationResult(
                model_name="test_model", raw_text="5", parsed_label=5,
                parse_success=True, label_logprobs=None,
                latency_ms=10.0, token_usage=None, raw_response=None,
            )
            cache.append_sample_at_temperature("test_model", "sadness", "v1", "item_0", 0.7, r)

        results = asyncio.run(collect_samples_at_temperature(
            adapter=adapter, items=items, cache=cache,
            temperature=0.7, n_samples=5, config=config,
            prompt_template_path=Path("prompts/ordinal_v1.txt"),
        ))

        # Should only make 2 API calls (5 - 3 = 2)
        assert api_calls == 2
        # Cache should now have 5 total
        assert cache.count_samples_at_temperature("test_model", "sadness", "v1", "item_0", 0.7) == 5


def test_evaluate_sweep_returns_results():
    """evaluate_temperature_sweep produces ConvergenceResult-compatible output."""
    from src.experiments.temperature_sweep import evaluate_temperature_sweep
    from src.data.schemas import CalibrationConfig
    from src.data.dataset import EmotionItem
    import numpy as np

    rng = np.random.RandomState(42)
    items = []
    for i in range(20):
        ratings = {f"e{j}": int(rng.randint(1, 11)) for j in range(3)}
        items.append(EmotionItem(
            item_id=f"item_{i:03d}", sentence=f"Sentence {i}",
            emotion="sadness", split="val" if i < 10 else "test",
            label_min=1, label_max=10, expert_ratings=ratings,
        ))

    # Simulated empirical distributions for each item
    empirical_dists = []
    for item in items:
        d = rng.dirichlet(np.ones(10)).tolist()
        empirical_dists.append(d)

    config = CalibrationConfig(methods=["temperature"], objectives=["rps"], target_types=["soft"])
    results = evaluate_temperature_sweep(
        items=items,
        empirical_dists=empirical_dists,
        calibration_config=config,
        model_name="test_model",
        emotion="sadness",
        temperature=0.7,
        n_samples=50,
    )

    assert len(results) > 0
    from src.experiments.convergence_runner import ConvergenceResult
    assert all(isinstance(r, ConvergenceResult) for r in results)
    methods = {r.method for r in results}
    assert "uncalibrated" in methods
    assert all(r.model == "test_model" for r in results)
    assert all(r.n == 50 for r in results)

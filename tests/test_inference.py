import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock

from src.adapters.base import ModelAdapter
from src.data.cache import InferenceCache
from src.data.dataset import EmotionItem
from src.inference.inference import InferenceOrchestrator
from src.data.schemas import GenerationResult, InferenceConfig


class FakeAdapter(ModelAdapter):
    def __init__(self, name: str, supports_logprobs: bool = True):
        super().__init__(name=name, model_id="fake-model", supports_logprobs=supports_logprobs)
        self._call_count = 0

    async def generate(self, prompt, label_space, config):
        self._call_count += 1
        return GenerationResult(
            model_name=self.name,
            raw_text="5",
            parsed_label=5,
            parse_success=True,
            label_logprobs={5: -0.3, 4: -1.0} if self.supports_logprobs else None,
            latency_ms=50.0,
            token_usage=None,
            raw_response=None,
        )


def test_call_with_parse_retry_uses_max_retries(make_generation_result):
    """_call_with_parse_retry should retry up to config.max_retries times."""
    adapter = AsyncMock()
    adapter.name = "test"
    adapter.supports_logprobs = True
    # Fail first 2 calls, succeed on 3rd
    adapter.generate = AsyncMock(side_effect=[
        make_generation_result(model_name="m", raw_text="bad", parsed_label=None, parse_success=False, latency_ms=1.0),
        make_generation_result(model_name="m", raw_text="bad", parsed_label=None, parse_success=False, latency_ms=1.0),
        make_generation_result(model_name="m", raw_text="5", latency_ms=1.0),
    ])

    orch = InferenceOrchestrator(cache=InferenceCache())
    config = InferenceConfig(max_retries=3)

    result = asyncio.run(orch._call_with_parse_retry(
        adapter, "prompt", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], config,
    ))
    assert result.parse_success is True
    assert adapter.generate.call_count == 3


def test_run_model_returns_results(make_emotion_item):
    from src.inference.inference import InferenceOrchestrator

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        orch = InferenceOrchestrator(cache=cache)
        adapter = FakeAdapter("test_model")
        items = [make_emotion_item(item_id=f"item_{i}", sentence=f"Test sentence {i}", emotion="sadness") for i in range(3)]
        config = InferenceConfig()

        results = asyncio.run(
            orch.run_model(adapter, items, config)
        )
        assert len(results) == 3
        assert all(r.parsed_label == 5 for r in results)


def test_cache_prevents_duplicate_calls(make_emotion_item):
    from src.inference.inference import InferenceOrchestrator

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        orch = InferenceOrchestrator(cache=cache)
        adapter = FakeAdapter("test_model")
        items = [make_emotion_item(item_id=f"item_{i}", sentence=f"Test sentence {i}", emotion="sadness") for i in range(3)]
        config = InferenceConfig()

        # Run twice
        asyncio.run(orch.run_model(adapter, items, config))
        asyncio.run(orch.run_model(adapter, items, config))

        # Adapter should only be called 3 times total (cached on second run)
        assert adapter._call_count == 3


def test_sampling_fallback_for_no_logprobs(make_emotion_item):
    from src.inference.inference import InferenceOrchestrator

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        config = InferenceConfig()
        config.fallback_sampling.n_samples = 5

        orch = InferenceOrchestrator(cache=cache)
        adapter = FakeAdapter("no_logprobs_model", supports_logprobs=False)
        items = [make_emotion_item(item_id="item_0", sentence="Test sentence 0", emotion="sadness")]

        results = asyncio.run(
            orch.run_model(adapter, items, config)
        )
        # Should still return one result per item
        assert len(results) == 1
        # Adapter called 1 greedy + n_samples times for the one item
        assert adapter._call_count == 6


def test_sample_config_copies_all_fields():
    """model_copy should carry over all InferenceConfig fields."""
    config = InferenceConfig(
        greedy_temperature=0.0,
        max_new_tokens=2,
        max_retries=5,
        max_concurrency=20,
    )
    config.fallback_sampling.temperature = 0.7
    sample_config = config.model_copy(update={"greedy_temperature": config.fallback_sampling.temperature})
    assert sample_config.greedy_temperature == 0.7
    assert sample_config.max_new_tokens == 2
    assert sample_config.max_retries == 5
    assert sample_config.max_concurrency == 20


def test_api_call_retries_429(make_generation_result):
    """_api_call should retry on transient 429 errors."""
    import openai
    import httpx

    # Simulate a 429 RateLimitError from the openai SDK
    raw_response = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
    rate_limit_error = openai.RateLimitError(
        message="rate limited",
        response=raw_response,
        body=None,
    )

    adapter = AsyncMock()
    adapter.name = "test"
    adapter.supports_logprobs = False
    ok_result = make_generation_result(model_name="test", raw_text="5", latency_ms=1.0)
    adapter.generate = AsyncMock(side_effect=[rate_limit_error, ok_result])

    orch = InferenceOrchestrator(cache=InferenceCache())
    config = InferenceConfig(max_retries=3)

    result = asyncio.run(orch._api_call(
        adapter, "prompt", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], config,
    ))
    assert result.parse_success is True
    assert adapter.generate.call_count == 2


def test_api_call_raises_non_transient():
    """_api_call should not retry on non-transient errors."""
    adapter = AsyncMock()
    adapter.name = "test"
    adapter.supports_logprobs = False
    adapter.generate = AsyncMock(side_effect=ValueError("bad input"))

    orch = InferenceOrchestrator(cache=InferenceCache())
    config = InferenceConfig(max_retries=3)

    import pytest
    with pytest.raises(ValueError, match="bad input"):
        asyncio.run(orch._api_call(
            adapter, "prompt", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], config,
        ))
    assert adapter.generate.call_count == 1


def test_run_all_models(make_emotion_item):
    from src.inference.inference import InferenceOrchestrator

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        orch = InferenceOrchestrator(cache=cache)
        adapters = [FakeAdapter("model_a"), FakeAdapter("model_b")]
        items = [make_emotion_item(item_id=f"item_{i}", sentence=f"Test sentence {i}", emotion="sadness") for i in range(2)]
        config = InferenceConfig()

        all_results = asyncio.run(
            orch.run_all(adapters, items, config)
        )
        assert len(all_results) == 2  # one list per model
        assert all(len(r) == 2 for r in all_results)


def test_render_prompt_with_few_shot_examples(tmp_path):
    from src.data.cache import InferenceCache
    from src.data.dataset import EmotionItem
    from src.inference.inference import InferenceOrchestrator

    template = tmp_path / "prompt.txt"
    template.write_text(
        "Rate {{emotion}} for: {{sentence}}\n"
        "{{examples}}"
        "Return one number from {{label_set}}"
    )

    orch = InferenceOrchestrator(
        cache=InferenceCache(),
        prompt_template_path=template,
        few_shot_examples=[
            {"sentence": "I am so sad.", "score": 8},
            {"sentence": "Nice day.", "score": 2},
        ],
    )
    item = EmotionItem(
        item_id="t1", sentence="test text", emotion="sadness", split="test",
    )
    prompt = orch._render_prompt(item)
    assert "I am so sad." in prompt
    assert "Score: 8" in prompt
    assert "Nice day." in prompt
    assert "Score: 2" in prompt
    assert "test text" in prompt


def test_render_prompt_zero_shot_no_examples(tmp_path):
    from src.data.cache import InferenceCache
    from src.data.dataset import EmotionItem
    from src.inference.inference import InferenceOrchestrator

    template = tmp_path / "prompt.txt"
    template.write_text(
        "Rate {{emotion}} for: {{sentence}}\n"
        "{{examples}}"
        "Return one number from {{label_set}}"
    )

    orch = InferenceOrchestrator(
        cache=InferenceCache(),
        prompt_template_path=template,
    )
    item = EmotionItem(
        item_id="t1", sentence="test text", emotion="sadness", split="test",
    )
    prompt = orch._render_prompt(item)
    assert "Examples:" not in prompt
    assert "test text" in prompt


def test_few_shot_changes_prompt_version(tmp_path):
    from src.data.cache import InferenceCache
    from src.inference.inference import InferenceOrchestrator

    template = tmp_path / "prompt.txt"
    template.write_text("{{sentence}} {{examples}}")

    orch_zero = InferenceOrchestrator(
        cache=InferenceCache(), prompt_template_path=template,
    )
    orch_few = InferenceOrchestrator(
        cache=InferenceCache(), prompt_template_path=template,
        few_shot_examples=[{"sentence": "x", "score": 5}],
    )
    assert orch_zero.prompt_version != orch_few.prompt_version

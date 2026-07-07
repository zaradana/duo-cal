import json
import tempfile
from pathlib import Path

from src.data.schemas import GenerationResult


def test_cache_miss_returns_none():
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        result = cache.get("model", "sadness", "v1", "abc123")
        assert result is None


def test_cache_put_and_get(make_generation_result):
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        original = make_generation_result(
            label_logprobs={5: -0.3, 4: -1.2},
            latency_ms=150.0,
            token_usage={"prompt_tokens": 10, "completion_tokens": 1},
        )
        cache.put("model", "sadness", "v1", "abc123", original)
        loaded = cache.get("model", "sadness", "v1", "abc123")
        assert loaded is not None
        assert loaded.parsed_label == 5
        assert loaded.label_logprobs == {5: -0.3, 4: -1.2}


def test_cache_deterministic_key():
    from src.data.cache import InferenceCache
    cache = InferenceCache(cache_dir=Path("/tmp/test"))
    key1 = cache._key_path("model", "sadness", "v1", "same_sentence")
    key2 = cache._key_path("model", "sadness", "v1", "same_sentence")
    assert key1 == key2


def test_cache_stores_multiple_results(make_generation_result):
    """For sampling fallback, cache stores a list of results."""
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        results = [
            make_generation_result(label_logprobs={5: -0.3, 4: -1.2}),
            make_generation_result(label_logprobs={5: -0.3, 4: -1.2}),
        ]
        cache.put_many("model", "sadness", "v1", "abc123", results)
        loaded = cache.get_many("model", "sadness", "v1", "abc123")
        assert loaded is not None
        assert len(loaded) == 2


def test_append_one_preserves_existing_on_sequential_calls():
    """5 sequential appends, verify get_many returns 5 results."""
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        for i in range(5):
            r = GenerationResult(
                model_name="test_model", raw_text=str(i), parsed_label=i+1,
                parse_success=True, label_logprobs={i+1: -0.3},
                latency_ms=100.0, token_usage=None, raw_response=None,
            )
            cache.append_one("model", "sadness", "v1", "item1", r)
        loaded = cache.get_many("model", "sadness", "v1", "item1")
        assert loaded is not None
        assert len(loaded) == 5
        assert [r.parsed_label for r in loaded] == [1, 2, 3, 4, 5]


def test_temp_key_encoding():
    from src.data.cache import InferenceCache
    cache = InferenceCache(cache_dir=Path("/tmp/test"))
    path = cache._key_path("model", "sadness", "v1", "item_0__temp_0.70")
    assert "item_0__temp_0.70" in str(path)


def test_temp_key_no_collision_with_greedy():
    from src.data.cache import InferenceCache
    cache = InferenceCache(cache_dir=Path("/tmp/test"))
    temp_path = cache._key_path("model", "sadness", "v1", "item_0__temp_0.70")
    greedy_path = cache._key_path("model", "sadness", "v1", "item_0__greedy")
    assert temp_path != greedy_path


def test_count_samples_at_temperature_empty():
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        count = cache.count_samples_at_temperature("model", "sadness", "v1", "item_0", 0.7)
        assert count == 0


def test_append_and_count_temperature_samples():
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        for i in range(3):
            r = GenerationResult(
                model_name="test", raw_text=str(i), parsed_label=i+1,
                parse_success=True, label_logprobs=None,
                latency_ms=100.0, token_usage=None, raw_response=None,
            )
            cache.append_sample_at_temperature("model", "sadness", "v1", "item_0", 0.7, r)
        assert cache.count_samples_at_temperature("model", "sadness", "v1", "item_0", 0.7) == 3


def test_append_does_not_affect_logprobs_cache(make_generation_result):
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        # Store a logprobs result
        logprobs_result = make_generation_result(label_logprobs={5: -0.3})
        cache.put("model", "sadness", "v1", "item_0", logprobs_result)
        # Append temperature samples
        for i in range(2):
            r = GenerationResult(
                model_name="test", raw_text=str(i), parsed_label=i+1,
                parse_success=True, label_logprobs=None,
                latency_ms=100.0, token_usage=None, raw_response=None,
            )
            cache.append_sample_at_temperature("model", "sadness", "v1", "item_0", 0.7, r)
        # Original logprobs result should be untouched
        loaded = cache.get("model", "sadness", "v1", "item_0")
        assert loaded is not None
        assert loaded.label_logprobs == {5: -0.3}
        # Temperature samples should be separate
        assert cache.count_samples_at_temperature("model", "sadness", "v1", "item_0", 0.7) == 2


def test_get_samples_at_temperature_returns_list():
    from src.data.cache import InferenceCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = InferenceCache(cache_dir=Path(tmpdir))
        for i in range(3):
            r = GenerationResult(
                model_name="test", raw_text=str(i), parsed_label=i+1,
                parse_success=True, label_logprobs=None,
                latency_ms=100.0, token_usage=None, raw_response=None,
            )
            cache.append_sample_at_temperature("model", "sadness", "v1", "item_0", 0.7, r)
        samples = cache.get_samples_at_temperature("model", "sadness", "v1", "item_0", 0.7)
        assert samples is not None
        assert len(samples) == 3
        assert samples[0].parsed_label == 1

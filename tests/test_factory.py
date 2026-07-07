"""Tests for src/adapters/factory.py."""
import pytest

from src.adapters.factory import build_adapters
from src.data.schemas import ExperimentConfig, ModelConfig


def test_build_adapters_passes_reasoning_effort():
    """build_adapters forwards reasoning_effort to adapters."""
    from unittest.mock import patch
    mc = ModelConfig(
        name="qwen3", adapter="openrouter",
        model_id="qwen/qwen3-14b", reasoning_effort="none",
    )
    config = ExperimentConfig.model_construct(
        experiment_name="test", models=[mc],
    )
    with patch("openai.AsyncOpenAI"):
        adapters = build_adapters(config)
    assert adapters[0].reasoning_effort == "none"


def test_build_adapters_creates_fireworks_adapter():
    """build_adapters creates FireworksAdapter for adapter='fireworks'."""
    from unittest.mock import patch
    from src.adapters.fireworks_adapter import FireworksAdapter
    mc = ModelConfig(
        name="qwen3", adapter="fireworks",
        model_id="accounts/fireworks/models/qwen3-8b",
        supports_logprobs=True,
    )
    config = ExperimentConfig.model_construct(
        experiment_name="test", models=[mc],
    )
    with patch("openai.AsyncOpenAI"):
        adapters = build_adapters(config)
    assert len(adapters) == 1
    assert isinstance(adapters[0], FireworksAdapter)


def test_build_adapters_rejects_unknown_type():
    """build_adapters should raise ValueError for unknown adapter type."""
    bad_model = ModelConfig.model_construct(
        name="bad-model",
        adapter="unknown_type",
        model_id="some-model-id",
        supports_logprobs=False,
        rpm=None,
    )
    config = ExperimentConfig.model_construct(
        experiment_name="test",
        models=[bad_model],
    )
    with pytest.raises(ValueError, match="unknown_type"):
        build_adapters(config)

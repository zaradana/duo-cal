# src/adapters/factory.py
"""Build model adapters from experiment config."""
from __future__ import annotations

from src.adapters.base import ModelAdapter
from src.core.logger import get_logger
from src.data.schemas import ExperimentConfig

logger = get_logger(__name__)


def build_adapters(config: ExperimentConfig) -> list[ModelAdapter]:
    """Build model adapters from config. Imports lazily to avoid missing API keys."""
    adapters = []
    for mc in config.models:
        if mc.adapter == "openai":
            from src.adapters.openai_adapter import OpenAIAdapter
            adapter = OpenAIAdapter(name=mc.name, model_id=mc.model_id, supports_logprobs=mc.supports_logprobs)
        elif mc.adapter == "openrouter":
            from src.adapters.openrouter_adapter import OpenRouterAdapter
            adapter = OpenRouterAdapter(name=mc.name, model_id=mc.model_id, supports_logprobs=mc.supports_logprobs, reasoning_effort=mc.reasoning_effort)
        elif mc.adapter == "gemini":
            from src.adapters.gemini_adapter import GeminiAdapter
            adapter = GeminiAdapter(name=mc.name, model_id=mc.model_id, supports_logprobs=mc.supports_logprobs)
        elif mc.adapter == "anthropic":
            from src.adapters.anthropic_adapter import AnthropicAdapter
            adapter = AnthropicAdapter(name=mc.name, model_id=mc.model_id, supports_logprobs=mc.supports_logprobs)
        elif mc.adapter == "fireworks":
            from src.adapters.fireworks_adapter import FireworksAdapter
            adapter = FireworksAdapter(name=mc.name, model_id=mc.model_id, supports_logprobs=mc.supports_logprobs, reasoning_effort=mc.reasoning_effort, max_new_tokens=mc.max_new_tokens)
        else:
            raise ValueError(f"Unknown adapter type: {mc.adapter!r}")
        adapter.rpm = mc.rpm
        adapters.append(adapter)
    return adapters

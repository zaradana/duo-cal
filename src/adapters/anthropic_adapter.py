from __future__ import annotations

import time

import anthropic

from src.adapters.base import ModelAdapter
from src.inference.prompts import parse_label
from src.data.schemas import GenerationResult, InferenceConfig


class AnthropicAdapter(ModelAdapter):
    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str | None = None,
        supports_logprobs: bool = False,
    ):
        super().__init__(name=name, model_id=model_id, supports_logprobs=supports_logprobs)
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    async def generate(
        self,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
    ) -> GenerationResult:
        t0 = time.monotonic()
        response = await self._client.messages.create(
            model=self.model_id,
            max_tokens=config.max_new_tokens,
            temperature=config.greedy_temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = (time.monotonic() - t0) * 1000

        raw_text = response.content[0].text if response.content else ""
        parsed = parse_label(raw_text, label_space)

        return GenerationResult(
            model_name=self.name,
            raw_text=raw_text,
            parsed_label=parsed,
            parse_success=parsed is not None,
            label_logprobs=None,
            latency_ms=latency,
            token_usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            },
            raw_response=None,
        )

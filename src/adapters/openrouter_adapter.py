from __future__ import annotations

import os
import time

import openai

from src.adapters._utils import extract_label_logprobs
from src.adapters.base import ModelAdapter
from src.inference.prompts import parse_label
from src.data.schemas import GenerationResult, InferenceConfig

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterAdapter(ModelAdapter):
    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str | None = None,
        supports_logprobs: bool = False,
        reasoning_effort: str | None = None,
    ):
        super().__init__(name=name, model_id=model_id, supports_logprobs=supports_logprobs, reasoning_effort=reasoning_effort)
        self._client = openai.AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
            base_url=OPENROUTER_BASE_URL,
        )

    async def generate(
        self,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
    ) -> GenerationResult:
        t0 = time.monotonic()
        kwargs = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.greedy_temperature,
            "max_tokens": config.max_new_tokens,
        }
        if self.supports_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = config.top_logprobs
        if self.reasoning_effort is not None:
            kwargs["extra_body"] = {"reasoning": {"effort": self.reasoning_effort}}

        response = await self._client.chat.completions.create(**kwargs)
        latency = (time.monotonic() - t0) * 1000

        choice = response.choices[0]
        raw_text = choice.message.content or ""
        parsed = parse_label(raw_text, label_space)

        label_logprobs = (
            extract_label_logprobs(choice.logprobs, label_space)
            if self.supports_logprobs else None
        )

        return GenerationResult(
            model_name=self.name,
            raw_text=raw_text,
            parsed_label=parsed,
            parse_success=parsed is not None,
            label_logprobs=label_logprobs,
            latency_ms=latency,
            token_usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
            raw_response=None,
        )

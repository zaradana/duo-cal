from __future__ import annotations

import os
import time

import openai

from src.adapters._utils import extract_label_logprobs
from src.adapters.base import ModelAdapter
from src.inference.prompts import parse_label
from src.data.schemas import GenerationResult, InferenceConfig

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"


class FireworksAdapter(ModelAdapter):
    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str | None = None,
        supports_logprobs: bool = False,
        reasoning_effort: str | None = None,
        max_new_tokens: int | None = None,
    ):
        super().__init__(name=name, model_id=model_id, supports_logprobs=supports_logprobs, reasoning_effort=reasoning_effort, max_new_tokens=max_new_tokens)
        self._client = openai.AsyncOpenAI(
            api_key=api_key or os.environ.get("FIREWORKS_API_KEY"),
            base_url=FIREWORKS_BASE_URL,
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
            "max_tokens": self.max_new_tokens or config.max_new_tokens,
        }
        if self.supports_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = min(config.top_logprobs, 5)
        if self.reasoning_effort is not None:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}

        response = await self._client.chat.completions.create(**kwargs)
        latency = (time.monotonic() - t0) * 1000

        choice = response.choices[0]
        raw_text = choice.message.content or ""
        # Some reasoning models put the answer in reasoning_content
        if not raw_text:
            reasoning = getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None)
            if reasoning:
                raw_text = reasoning
        parsed = parse_label(raw_text, label_space)

        label_logprobs = (
            extract_label_logprobs(choice.logprobs, label_space)
            if self.supports_logprobs else None
        )

        # Capture raw response when parsing fails for debugging
        raw_resp = None
        if not parsed:
            try:
                raw_resp = str(choice.message)
            except Exception:
                pass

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
            raw_response=raw_resp,
        )

from __future__ import annotations

import time

from google import genai
from google.genai import types

from src.adapters.base import ModelAdapter
from src.inference.prompts import parse_label
from src.data.schemas import GenerationResult, InferenceConfig


class GeminiAdapter(ModelAdapter):
    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str | None = None,
        supports_logprobs: bool = False,
    ):
        super().__init__(name=name, model_id=model_id, supports_logprobs=supports_logprobs)
        self._client = genai.Client(api_key=api_key)

    async def generate(
        self,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
    ) -> GenerationResult:
        label_strs = {str(k) for k in label_space}
        t0 = time.monotonic()
        gen_config = types.GenerateContentConfig(
            temperature=config.greedy_temperature,
            max_output_tokens=config.max_new_tokens,
        )
        # Gemini 2.5 Pro requires thinking mode; only disable for models that allow it
        if "pro" not in self.model_id.lower():
            gen_config.thinking_config = types.ThinkingConfig(thinking_budget=0)
        if self.supports_logprobs:
            gen_config.response_logprobs = True
            gen_config.logprobs = config.top_logprobs

        response = await self._client.aio.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=gen_config,
        )
        latency = (time.monotonic() - t0) * 1000

        raw_text = self._extract_text(response)
        parsed = parse_label(raw_text, label_space)

        # Extract label logprobs from Gemini response
        label_logprobs = (
            self._extract_logprobs(response, label_strs, label_space)
            if self.supports_logprobs else None
        )

        usage = None
        if response.usage_metadata:
            usage = {
                "prompt_tokens": response.usage_metadata.prompt_token_count or 0,
                "completion_tokens": response.usage_metadata.candidates_token_count or 0,
            }

        # Store raw response for debugging when text extraction fails
        raw_resp = None
        if not raw_text:
            try:
                raw_resp = str(response)
            except Exception:
                pass

        return GenerationResult(
            model_name=self.name,
            raw_text=raw_text,
            parsed_label=parsed,
            parse_success=parsed is not None,
            label_logprobs=label_logprobs,
            latency_ms=latency,
            token_usage=usage,
            raw_response=raw_resp,
        )

    @staticmethod
    def _extract_text(response) -> str:
        """Extract text from Gemini response, handling edge cases."""
        try:
            if response.text:
                return response.text
        except (ValueError, AttributeError):
            pass
        # Fallback: dig into candidates directly
        try:
            for candidate in response.candidates:
                for part in candidate.content.parts:
                    if part.text:
                        return part.text.strip()
        except (AttributeError, IndexError, TypeError):
            pass
        return ""

    @staticmethod
    def _extract_logprobs(response, label_strs: set[str], label_space: list[int]) -> dict[int, float] | None:
        """Extract label logprobs from Gemini's logprobs_result."""
        try:
            candidate = response.candidates[0]
            if not candidate.logprobs_result or not candidate.logprobs_result.top_candidates:
                return None

            # Use the first token position (we request max_output_tokens=1)
            top = candidate.logprobs_result.top_candidates[0]
            if not top.candidates:
                return None

            result = {}
            for c in top.candidates:
                token = c.token.strip() if c.token else ""
                if token in label_strs:
                    result[int(token)] = c.log_probability
            return result if result else None
        except (IndexError, AttributeError):
            return None

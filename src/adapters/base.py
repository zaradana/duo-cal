from __future__ import annotations

from abc import ABC, abstractmethod

from src.data.schemas import GenerationResult, InferenceConfig


class ModelAdapter(ABC):
    def __init__(
        self,
        name: str,
        model_id: str,
        supports_logprobs: bool = False,
        reasoning_effort: str | None = None,
        max_new_tokens: int | None = None,
    ):
        self.name = name
        self.model_id = model_id
        self.supports_logprobs = supports_logprobs
        self.reasoning_effort = reasoning_effort
        self.max_new_tokens = max_new_tokens
        self.rpm: int | None = None

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
    ) -> GenerationResult: ...

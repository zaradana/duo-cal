"""Shared test fixtures for ordinal_sentiments test suite."""
import pytest

from src.data.dataset import EmotionItem
from src.data.schemas import GenerationResult


@pytest.fixture
def make_generation_result():
    """Factory fixture for GenerationResult with sensible defaults."""
    def _factory(
        *,
        model_name: str = "test_model",
        raw_text: str = "5",
        parsed_label: int | None = 5,
        parse_success: bool = True,
        label_logprobs: dict[int, float] | None = None,
        latency_ms: float = 10.0,
        token_usage: dict | None = None,
        raw_response: dict | str | None = None,
    ) -> GenerationResult:
        return GenerationResult(
            model_name=model_name,
            raw_text=raw_text,
            parsed_label=parsed_label,
            parse_success=parse_success,
            label_logprobs=label_logprobs,
            latency_ms=latency_ms,
            token_usage=token_usage,
            raw_response=raw_response,
        )
    return _factory


@pytest.fixture
def make_emotion_item():
    """Factory fixture for EmotionItem with sensible defaults."""
    def _factory(
        *,
        item_id: str = "item_0",
        sentence: str | None = None,
        emotion: str = "test_emotion",
        split: str = "test",
        score: int = 5,
        expert_ratings: dict[str, int] | None = None,
        crowd_ratings: dict[str, int] | None = None,
    ) -> EmotionItem:
        return EmotionItem(
            item_id=item_id,
            sentence=sentence if sentence is not None else f"sentence_{item_id}",
            emotion=emotion,
            split=split,
            expert_ratings=expert_ratings if expert_ratings is not None else {"expert1": score},
            crowd_ratings=crowd_ratings if crowd_ratings is not None else {},
        )
    return _factory

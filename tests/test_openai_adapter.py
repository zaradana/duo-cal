import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from src.data.schemas import InferenceConfig


def _make_mock_response(content: str, logprobs=None):
    """Build a mock OpenAI ChatCompletion response."""
    choice = MagicMock()
    choice.message.content = content
    choice.finish_reason = "stop"
    choice.logprobs = logprobs

    response = MagicMock()
    response.choices = [choice]
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 1
    return response


def test_openai_adapter_greedy():
    from src.adapters.openai_adapter import OpenAIAdapter

    mock_response = _make_mock_response("5")

    with patch("openai.AsyncOpenAI") as MockClient:
        client_instance = AsyncMock()
        client_instance.chat.completions.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = OpenAIAdapter(name="gpt_4o", model_id="gpt-4o")
        result = asyncio.run(
            adapter.generate(
                prompt="Test sentence",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )
    assert result.parsed_label == 5
    assert result.parse_success is True


def test_openai_adapter_extracts_logprobs():
    from src.adapters.openai_adapter import OpenAIAdapter

    # Mock logprobs structure
    token_logprob = MagicMock()
    token_logprob.token = "5"
    token_logprob.logprob = -0.5

    top1 = MagicMock()
    top1.token = "5"
    top1.logprob = -0.5
    top2 = MagicMock()
    top2.token = "4"
    top2.logprob = -1.2
    top3 = MagicMock()
    top3.token = "6"
    top3.logprob = -1.5

    token_logprob.top_logprobs = [top1, top2, top3]

    logprobs = MagicMock()
    logprobs.content = [token_logprob]

    mock_response = _make_mock_response("5", logprobs=logprobs)

    with patch("openai.AsyncOpenAI") as MockClient:
        client_instance = AsyncMock()
        client_instance.chat.completions.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = OpenAIAdapter(name="gpt_4o", model_id="gpt-4o", supports_logprobs=True)
        result = asyncio.run(
            adapter.generate(
                prompt="Test sentence",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )
    assert result.label_logprobs is not None
    assert 5 in result.label_logprobs
    assert 4 in result.label_logprobs
    assert result.label_logprobs[5] == -0.5


def test_openai_adapter_parse_failure():
    from src.adapters.openai_adapter import OpenAIAdapter

    mock_response = _make_mock_response("I think it's about a 5 or maybe 6")

    with patch("openai.AsyncOpenAI") as MockClient:
        client_instance = AsyncMock()
        client_instance.chat.completions.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = OpenAIAdapter(name="gpt_4o", model_id="gpt-4o")
        result = asyncio.run(
            adapter.generate(
                prompt="Test",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )
    assert result.parse_success is False
    assert result.parsed_label is None


def test_openai_no_logprobs_when_disabled():
    """OpenAIAdapter should NOT request logprobs when supports_logprobs=False."""
    from src.adapters.openai_adapter import OpenAIAdapter

    mock_response = _make_mock_response("5")

    with patch("openai.AsyncOpenAI") as MockClient:
        client_instance = AsyncMock()
        mock_create = AsyncMock(return_value=mock_response)
        client_instance.chat.completions.create = mock_create
        MockClient.return_value = client_instance

        adapter = OpenAIAdapter(name="gpt_4o", model_id="gpt-4o", supports_logprobs=False)
        asyncio.run(
            adapter.generate(
                prompt="Test sentence",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )

    call_kwargs = mock_create.call_args.kwargs
    assert "logprobs" not in call_kwargs
    assert "top_logprobs" not in call_kwargs

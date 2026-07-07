import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from src.data.schemas import InferenceConfig


def _make_mock_response(content: str, input_tokens: int = 10, output_tokens: int = 1):
    """Build a mock Anthropic Messages response."""
    content_block = MagicMock()
    content_block.text = content

    response = MagicMock()
    response.content = [content_block]
    response.usage.input_tokens = input_tokens
    response.usage.output_tokens = output_tokens
    return response


def test_anthropic_adapter_happy_path():
    """Happy path — generate returns GenerationResult with correct parsed_label and raw_text."""
    from src.adapters.anthropic_adapter import AnthropicAdapter

    mock_response = _make_mock_response("7")

    with patch("anthropic.AsyncAnthropic") as MockClient:
        client_instance = AsyncMock()
        client_instance.messages.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = AnthropicAdapter(name="claude", model_id="claude-3-5-sonnet-20241022")
        result = asyncio.run(
            adapter.generate(
                prompt="Rate this sentence on a scale of 1-10.",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )

    assert result.parsed_label == 7
    assert result.raw_text == "7"
    assert result.parse_success is True
    assert result.model_name == "claude"


def test_anthropic_adapter_token_usage_mapping():
    """Token usage — input_tokens/output_tokens mapped to prompt_tokens/completion_tokens."""
    from src.adapters.anthropic_adapter import AnthropicAdapter

    mock_response = _make_mock_response("3", input_tokens=42, output_tokens=5)

    with patch("anthropic.AsyncAnthropic") as MockClient:
        client_instance = AsyncMock()
        client_instance.messages.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = AnthropicAdapter(name="claude", model_id="claude-3-5-sonnet-20241022")
        result = asyncio.run(
            adapter.generate(
                prompt="Test sentence",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )

    assert result.token_usage["prompt_tokens"] == 42
    assert result.token_usage["completion_tokens"] == 5


def test_anthropic_adapter_label_logprobs_always_none():
    """label_logprobs is always None — Anthropic does not expose logprobs."""
    from src.adapters.anthropic_adapter import AnthropicAdapter

    mock_response = _make_mock_response("5")

    with patch("anthropic.AsyncAnthropic") as MockClient:
        client_instance = AsyncMock()
        client_instance.messages.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = AnthropicAdapter(name="claude", model_id="claude-3-5-sonnet-20241022")
        result = asyncio.run(
            adapter.generate(
                prompt="Test sentence",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )

    assert result.label_logprobs is None


def test_anthropic_adapter_parse_failure():
    """Ambiguous response — parse_success is False and parsed_label is None."""
    from src.adapters.anthropic_adapter import AnthropicAdapter

    mock_response = _make_mock_response("I'd say somewhere between 4 and 6")

    with patch("anthropic.AsyncAnthropic") as MockClient:
        client_instance = AsyncMock()
        client_instance.messages.create = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = AnthropicAdapter(name="claude", model_id="claude-3-5-sonnet-20241022")
        result = asyncio.run(
            adapter.generate(
                prompt="Test sentence",
                label_space=list(range(1, 11)),
                config=InferenceConfig(),
            )
        )

    assert result.parse_success is False
    assert result.parsed_label is None


def test_anthropic_adapter_supports_logprobs_defaults_false():
    """supports_logprobs should default to False."""
    from src.adapters.anthropic_adapter import AnthropicAdapter

    with patch("anthropic.AsyncAnthropic"):
        adapter = AnthropicAdapter(name="claude", model_id="claude-3-5-sonnet-20241022")

    assert adapter.supports_logprobs is False

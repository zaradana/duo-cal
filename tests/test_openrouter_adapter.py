import asyncio
from unittest.mock import AsyncMock, MagicMock, patch


def test_openrouter_adapter_uses_openai_client_with_custom_base():
    """OpenRouter adapter wraps OpenAI client with different base_url."""
    from src.adapters.openrouter_adapter import OpenRouterAdapter

    with patch("openai.AsyncOpenAI") as MockClient:
        adapter = OpenRouterAdapter(name="deepseek_v4", model_id="deepseek/deepseek-chat")
        call_args = MockClient.call_args
        assert "openrouter.ai" in str(call_args)


def test_openrouter_adapter_generate():
    from src.adapters.openrouter_adapter import OpenRouterAdapter
    from src.data.schemas import InferenceConfig

    choice = MagicMock()
    choice.message.content = "7"
    choice.finish_reason = "stop"
    choice.logprobs = None
    response = MagicMock()
    response.choices = [choice]
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 1

    with patch("openai.AsyncOpenAI") as MockClient:
        client_instance = AsyncMock()
        client_instance.chat.completions.create = AsyncMock(return_value=response)
        MockClient.return_value = client_instance

        adapter = OpenRouterAdapter(name="deepseek_v4", model_id="deepseek/deepseek-chat")
        result = asyncio.run(
            adapter.generate("Test", list(range(1, 11)), InferenceConfig())
        )
    assert result.parsed_label == 7
    assert result.parse_success is True

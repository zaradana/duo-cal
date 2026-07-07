from src.data.schemas import GenerationResult


def test_model_adapter_init_sets_attributes():
    """ModelAdapter.__init__ sets name, model_id, supports_logprobs, rpm."""
    from unittest.mock import patch
    from src.adapters.openai_adapter import OpenAIAdapter

    with patch("openai.AsyncOpenAI"):
        adapter = OpenAIAdapter(name="gpt4", model_id="gpt-4o", supports_logprobs=True)
    assert adapter.name == "gpt4"
    assert adapter.model_id == "gpt-4o"
    assert adapter.supports_logprobs is True
    assert adapter.rpm is None


def test_model_adapter_init_defaults():
    """ModelAdapter.__init__ defaults supports_logprobs=False, rpm=None."""
    from unittest.mock import patch
    from src.adapters.gemini_adapter import GeminiAdapter

    with patch("google.genai.Client"):
        adapter = GeminiAdapter(name="gemini", model_id="gemini-2.5-flash")
    assert adapter.supports_logprobs is False
    assert adapter.rpm is None


def test_openrouter_adapter_reasoning_effort_none():
    """OpenRouterAdapter with reasoning_effort='none' passes extra_body to disable reasoning."""
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.adapters.openrouter_adapter import OpenRouterAdapter
    from src.data.schemas import InferenceConfig

    with patch("openai.AsyncOpenAI") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        adapter = OpenRouterAdapter(
            name="qwen3", model_id="qwen/qwen3-14b",
            supports_logprobs=True, reasoning_effort="none",
        )

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "5"
        mock_response.choices[0].logprobs = None
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 1
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        import asyncio
        asyncio.run(adapter.generate("test prompt", list(range(1, 11)), InferenceConfig()))

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert "extra_body" in call_kwargs
        assert call_kwargs["extra_body"].get("reasoning", {}).get("effort") == "none"


def test_openrouter_adapter_no_extra_body_by_default():
    """OpenRouterAdapter without reasoning_effort does not pass extra_body."""
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.adapters.openrouter_adapter import OpenRouterAdapter
    from src.data.schemas import InferenceConfig

    with patch("openai.AsyncOpenAI") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        adapter = OpenRouterAdapter(
            name="kimi", model_id="moonshotai/kimi-k2",
            supports_logprobs=True,
        )

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "5"
        mock_response.choices[0].logprobs = None
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 1
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        import asyncio
        asyncio.run(adapter.generate("test prompt", list(range(1, 11)), InferenceConfig()))

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert "extra_body" not in call_kwargs


def test_fireworks_adapter_max_new_tokens_override():
    """FireworksAdapter uses per-model max_new_tokens when set."""
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.data.schemas import InferenceConfig

    with patch("openai.AsyncOpenAI") as mock_cls:
        from src.adapters.fireworks_adapter import FireworksAdapter

        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        adapter = FireworksAdapter(
            name="gpt-oss", model_id="gpt-oss-120b",
            supports_logprobs=True, max_new_tokens=16,
        )

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "5"
        mock_choice.logprobs = None
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 1
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        import asyncio
        asyncio.run(adapter.generate("test", list(range(1, 11)), InferenceConfig(max_new_tokens=2)))

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        # Should use adapter override (16), not global config (2)
        assert call_kwargs["max_tokens"] == 16


def test_fireworks_adapter_init():
    """FireworksAdapter stores attributes and creates AsyncOpenAI client with Fireworks base URL."""
    from unittest.mock import patch
    with patch("openai.AsyncOpenAI") as mock_cls:
        from src.adapters.fireworks_adapter import FireworksAdapter
        adapter = FireworksAdapter(
            name="qwen3", model_id="accounts/fireworks/models/qwen3-8b",
            supports_logprobs=True,
        )
    assert adapter.name == "qwen3"
    assert adapter.supports_logprobs is True
    # Verify base_url is Fireworks
    call_kwargs = mock_cls.call_args[1]
    assert "fireworks.ai" in call_kwargs["base_url"]


def test_fireworks_adapter_generate_with_logprobs():
    """FireworksAdapter extracts logprobs using OpenAI-compatible format."""
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.data.schemas import InferenceConfig

    with patch("openai.AsyncOpenAI") as mock_cls:
        from src.adapters.fireworks_adapter import FireworksAdapter

        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        adapter = FireworksAdapter(
            name="qwen3", model_id="accounts/fireworks/models/qwen3-8b",
            supports_logprobs=True,
        )

        # OpenAI-compatible logprobs format
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "5"
        mock_top1 = MagicMock(token="5", logprob=-0.3)
        mock_top2 = MagicMock(token="3", logprob=-1.5)
        mock_content = MagicMock(top_logprobs=[mock_top1, mock_top2])
        mock_choice.logprobs.content = [mock_content]
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 1
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        import asyncio
        result = asyncio.run(adapter.generate("test", list(range(1, 11)), InferenceConfig()))

    assert result.parsed_label == 5
    assert result.label_logprobs[5] == -0.3
    assert result.label_logprobs[3] == -1.5


def test_fireworks_adapter_reasoning_effort_none():
    """FireworksAdapter with reasoning_effort='none' passes extra_body."""
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.data.schemas import InferenceConfig

    with patch("openai.AsyncOpenAI") as mock_cls:
        from src.adapters.fireworks_adapter import FireworksAdapter

        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        adapter = FireworksAdapter(
            name="qwen3", model_id="fireworks/qwen3-8b",
            supports_logprobs=True, reasoning_effort="none",
        )

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "5"
        mock_choice.logprobs = None
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 1
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        import asyncio
        asyncio.run(adapter.generate("test", list(range(1, 11)), InferenceConfig()))

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["extra_body"]["reasoning_effort"] == "none"


def test_fireworks_adapter_reasoning_effort_low():
    """FireworksAdapter with reasoning_effort='low' passes it in extra_body."""
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.data.schemas import InferenceConfig

    with patch("openai.AsyncOpenAI") as mock_cls:
        from src.adapters.fireworks_adapter import FireworksAdapter

        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        adapter = FireworksAdapter(
            name="gpt-oss", model_id="gpt-oss-120b",
            supports_logprobs=True, reasoning_effort="low",
        )

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "5"
        mock_choice.logprobs = None
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 1
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        import asyncio
        asyncio.run(adapter.generate("test", list(range(1, 11)), InferenceConfig()))

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["extra_body"]["reasoning_effort"] == "low"


def test_adapters_no_duplicate_attribute_assignment():
    """After refactor, adapters delegate to super().__init__ for shared attrs."""
    import inspect
    from src.adapters.openai_adapter import OpenAIAdapter
    from src.adapters.openrouter_adapter import OpenRouterAdapter
    from src.adapters.gemini_adapter import GeminiAdapter
    from src.adapters.anthropic_adapter import AnthropicAdapter

    for cls in [OpenAIAdapter, OpenRouterAdapter, GeminiAdapter, AnthropicAdapter]:
        source = inspect.getsource(cls.__init__)
        # After refactor, __init__ should NOT directly assign self.name
        assert "self.name" not in source, f"{cls.__name__}.__init__ still assigns self.name directly"

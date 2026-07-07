import asyncio
import math
from unittest.mock import AsyncMock, MagicMock, patch


def test_gemini_adapter_generate():
    from src.adapters.gemini_adapter import GeminiAdapter
    from src.data.schemas import InferenceConfig

    mock_response = MagicMock()
    mock_response.text = "8"

    with patch("google.genai.Client") as MockClient:
        client_instance = MagicMock()
        # google-genai uses async generate_content
        client_instance.aio.models.generate_content = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = GeminiAdapter(name="gemini_3_flash", model_id="gemini-2.0-flash")
        result = asyncio.run(
            adapter.generate("Test", list(range(1, 11)), InferenceConfig())
        )
    assert result.parsed_label == 8
    assert result.parse_success is True
    assert result.label_logprobs is None  # Gemini has limited logprobs


def test_gemini_extracts_logprobs_when_available():
    from src.adapters.gemini_adapter import GeminiAdapter
    from src.data.schemas import InferenceConfig

    # Build mock token candidates for tokens "1" through "10"
    log_probs = {str(i): math.log(1.0 / 10) for i in range(1, 11)}

    def make_token_candidate(token, log_prob):
        c = MagicMock()
        c.token = token
        c.log_probability = log_prob
        return c

    top_position = MagicMock()
    top_position.candidates = [
        make_token_candidate(tok, lp) for tok, lp in log_probs.items()
    ]

    logprobs_result = MagicMock()
    logprobs_result.top_candidates = [top_position]

    mock_candidate = MagicMock()
    mock_candidate.logprobs_result = logprobs_result

    mock_response = MagicMock()
    mock_response.text = "5"
    mock_response.candidates = [mock_candidate]

    with patch("google.genai.Client") as MockClient:
        client_instance = MagicMock()
        client_instance.aio.models.generate_content = AsyncMock(return_value=mock_response)
        MockClient.return_value = client_instance

        adapter = GeminiAdapter(
            name="gemini_3_flash",
            model_id="gemini-2.0-flash",
            supports_logprobs=True,
        )
        result = asyncio.run(
            adapter.generate("Test", list(range(1, 11)), InferenceConfig())
        )

    assert result.label_logprobs is not None
    assert isinstance(result.label_logprobs, dict)
    # Keys must be ints, values must be floats
    for key, val in result.label_logprobs.items():
        assert isinstance(key, int)
        assert isinstance(val, float)
    # All label-space tokens should be present
    assert set(result.label_logprobs.keys()) == set(range(1, 11))
    # Values should match the mocked log probabilities
    for label in range(1, 11):
        assert math.isclose(result.label_logprobs[label], math.log(1.0 / 10))

from __future__ import annotations

import os
from pathlib import Path

from src.core.logger import get_logger

logger = get_logger(__name__)

# Map adapter type to the env var each SDK expects
ADAPTER_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def load_dotenv(path: Path | None = None) -> None:
    """Load .env file into os.environ. No-op if file not found."""
    env_path = path or Path(".env")
    if not env_path.exists():
        logger.debug(f"No .env file at {env_path}")
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if key and key not in os.environ:
                os.environ[key] = value


def validate_api_keys(adapter_types: list[str]) -> list[str]:
    """Check that required API keys are set. Returns list of missing keys."""
    missing = []
    for adapter_type in adapter_types:
        env_key = ADAPTER_ENV_KEYS.get(adapter_type)
        if env_key and not os.environ.get(env_key):
            missing.append(env_key)
    return missing

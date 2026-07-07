"""Tests for src/core/env.py and src/core/utils.py."""
import os
import tempfile
from pathlib import Path

import numpy as np


# --- core/utils tests ---

def test_label_logprobs_to_logits_basic():
    from src.core.utils import label_logprobs_to_logits
    logits = label_logprobs_to_logits({1: -0.5, 5: -1.0, 10: -2.0}, label_min=1, label_k=10)
    assert logits[0] == -0.5   # label 1 → index 0
    assert logits[4] == -1.0   # label 5 → index 4
    assert logits[9] == -2.0   # label 10 → index 9
    assert logits[1] == -100.0  # missing label → sentinel


def test_label_logprobs_to_logits_empty():
    from src.core.utils import label_logprobs_to_logits
    logits = label_logprobs_to_logits({}, label_min=1, label_k=10)
    assert len(logits) == 10
    assert all(v == -100.0 for v in logits)


def test_label_logprobs_to_logits_out_of_range():
    from src.core.utils import label_logprobs_to_logits
    logits = label_logprobs_to_logits({0: -1.0, 11: -2.0, 5: -0.5}, label_min=1, label_k=10)
    # Out-of-range labels ignored, only label 5 set
    assert logits[4] == -0.5
    assert logits[0] == -100.0
    assert logits[9] == -100.0


def test_label_logprobs_to_logits_custom_range():
    from src.core.utils import label_logprobs_to_logits
    logits = label_logprobs_to_logits({1: -0.5, 3: -1.0}, label_min=1, label_k=5)
    assert len(logits) == 5
    assert logits[0] == -0.5
    assert logits[2] == -1.0


# --- core/env tests ---

def test_load_dotenv_loads_vars():
    from src.core.env import load_dotenv
    with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
        f.write("TEST_ORDINAL_KEY_ABC=test_value_123\n")
        f.write("# This is a comment\n")
        f.write("\n")
        f.write("TEST_ORDINAL_KEY_DEF=another_value\n")
        env_path = Path(f.name)
    try:
        # Clean up any pre-existing values
        os.environ.pop("TEST_ORDINAL_KEY_ABC", None)
        os.environ.pop("TEST_ORDINAL_KEY_DEF", None)

        load_dotenv(env_path)
        assert os.environ["TEST_ORDINAL_KEY_ABC"] == "test_value_123"
        assert os.environ["TEST_ORDINAL_KEY_DEF"] == "another_value"
    finally:
        os.environ.pop("TEST_ORDINAL_KEY_ABC", None)
        os.environ.pop("TEST_ORDINAL_KEY_DEF", None)
        env_path.unlink()


def test_load_dotenv_does_not_overwrite():
    from src.core.env import load_dotenv
    with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
        f.write("TEST_ORDINAL_EXISTING=new_value\n")
        env_path = Path(f.name)
    try:
        os.environ["TEST_ORDINAL_EXISTING"] = "original"
        load_dotenv(env_path)
        assert os.environ["TEST_ORDINAL_EXISTING"] == "original"
    finally:
        os.environ.pop("TEST_ORDINAL_EXISTING", None)
        env_path.unlink()


def test_load_dotenv_missing_file():
    from src.core.env import load_dotenv
    # Should not raise
    load_dotenv(Path("/nonexistent/.env"))


def test_validate_api_keys_missing():
    from src.core.env import validate_api_keys
    os.environ.pop("OPENAI_API_KEY", None)
    missing = validate_api_keys(["openai"])
    assert "OPENAI_API_KEY" in missing


def test_validate_api_keys_present():
    from src.core.env import validate_api_keys
    os.environ["OPENAI_API_KEY"] = "test"
    try:
        missing = validate_api_keys(["openai"])
        assert missing == []
    finally:
        os.environ.pop("OPENAI_API_KEY", None)


def test_validate_api_keys_csv_ignored():
    from src.core.env import validate_api_keys
    missing = validate_api_keys(["csv"])
    assert missing == []

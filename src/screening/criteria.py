"""Load inclusion criteria from docs/inclusion/ markdown files."""
from __future__ import annotations

from pathlib import Path

from src.core.logger import get_logger

logger = get_logger(__name__)

# Map construct name -> filename prefix
CONSTRUCTS = {
    "depression": "01_depression_inclusion.md",
    "helplessness": "02_helplessness_inclusion.md",
    "anxiety": "03_anxiety_inclusion.md",
    "hopelessness": "04_hopelessness_inclusion.md",
    "rumination": "05_rumination_inclusion.md",
    "self_worth": "06_self_worth_inclusion.md",
    "social_withdrawal": "07_social_withdrawal_inclusion.md",
}

# Max level per construct (for validation)
CONSTRUCT_MAX_LEVEL = {
    "depression": 7,
    "helplessness": 6,
    "anxiety": 6,
    "hopelessness": 5,
    "rumination": 4,
    "self_worth": 4,
    "social_withdrawal": 4,
}


def load_criteria(construct: str, docs_dir: Path | None = None) -> str:
    """Load the full inclusion criteria markdown for a construct."""
    if construct not in CONSTRUCTS:
        raise ValueError(f"Unknown construct: {construct}. Valid: {list(CONSTRUCTS.keys())}")

    docs_dir = docs_dir or Path("prompts/inclusion")
    path = docs_dir / CONSTRUCTS[construct]
    if not path.exists():
        raise FileNotFoundError(f"Criteria file not found: {path}")

    return path.read_text()


def list_constructs() -> list[str]:
    return list(CONSTRUCTS.keys())

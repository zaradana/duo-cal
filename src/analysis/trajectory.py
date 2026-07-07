# src/analysis/trajectory.py
"""Load and process multi-turn conversation data for trajectory analysis."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_conversation(
    conversation_path: Path,
    role_filter: str = "user",
) -> list[dict]:
    """Load conversation turns from a CSV file.

    Supports two formats:
    - role,msg — filters by role_filter, assigns sequential turn_ids
    - turn_id,sentence,score — legacy format with pre-assigned turn IDs

    Args:
        conversation_path: Path to a CSV file (or directory containing expert*.csv for legacy).
        role_filter: Which role to extract turns for (default: "user").

    Returns:
        List of {turn_id, sentence} dicts sorted by turn_id.
        If the CSV has a 'score' column, includes 'true_score'.
    """
    # Support both file and directory paths
    if conversation_path.is_dir():
        csvs = sorted(conversation_path.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found in {conversation_path}")
        conversation_path = csvs[0]

    df = pd.read_csv(conversation_path)

    # Detect format
    if "role" in df.columns and "msg" in df.columns:
        # role,msg format — filter to specified role, assign turn_ids
        filtered = df[df["role"] == role_filter].reset_index(drop=True)
        turns = []
        for i, (_, row) in enumerate(filtered.iterrows()):
            turn = {
                "turn_id": i + 1,
                "sentence": str(row["msg"]).strip(),
            }
            if "score" in df.columns:
                turn["true_score"] = int(row["score"])
            turns.append(turn)
    elif "turn_id" in df.columns and "sentence" in df.columns:
        # Legacy format
        turns = []
        for _, row in df.iterrows():
            turn = {
                "turn_id": int(row["turn_id"]),
                "sentence": str(row["sentence"]).strip(),
            }
            if "score" in df.columns:
                turn["true_score"] = int(row["score"])
            turns.append(turn)
    else:
        raise ValueError(
            f"Unrecognized CSV format in {conversation_path}. "
            "Expected columns: (role, msg) or (turn_id, sentence)"
        )

    turns.sort(key=lambda t: t["turn_id"])
    return turns


def build_trajectory_data(
    turns: list[dict],
    model_predictions: dict[str, list[int | None]],
    model_distributions: dict[str, list[list[float] | None]] | None = None,
) -> dict:
    """Structure trajectory data for plotting.

    Model predictions may contain None for turns where the emotion
    is not present (model returned 0). These are preserved as-is;
    the plotting layer skips them.

    model_distributions: optional raw probability distributions per turn,
    used by expected-score and stacked-area plot styles. None entries
    correspond to turns where the emotion is not present.
    """
    result = {
        "turn_ids": [t["turn_id"] for t in turns],
        "sentences": [t["sentence"] for t in turns],
        "models": model_predictions,
    }
    if model_distributions is not None:
        result["distributions"] = model_distributions
    if turns and "true_score" in turns[0]:
        result["true_scores"] = [t["true_score"] for t in turns]
    return result

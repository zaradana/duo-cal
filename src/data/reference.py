# src/reference.py
"""Create and apply reference.csv and median.csv files for stable item IDs."""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

from src.core.logger import get_logger

logger = get_logger(__name__)

REFERENCE_FILENAME = "reference.csv"
MEDIAN_FILENAME = "median.csv"


def create_reference(csv_path: Path) -> Path:
    """Create reference.csv in the same directory from a source CSV.

    Assigns sequential item IDs (item_001, item_002, ...) keyed to sentences.
    If reference.csv already exists, returns its path without overwriting.
    """
    emotion_dir = csv_path.parent
    ref_path = emotion_dir / REFERENCE_FILENAME

    if ref_path.exists():
        logger.info(f"reference.csv already exists at {ref_path}")
        return ref_path

    df = pd.read_csv(csv_path)
    if "sentences" not in df.columns:
        raise ValueError(f"CSV {csv_path} missing 'sentences' column")

    ref_df = pd.DataFrame({
        "item_id": [f"item_{i+1:03d}" for i in range(len(df))],
        "sentences": df["sentences"],
    })
    ref_df.to_csv(ref_path, index=False)
    logger.info(f"Created {ref_path} with {len(ref_df)} items")
    return ref_path


def load_reference(emotion_dir: Path) -> dict[str, str]:
    """Load reference.csv and return {sentence: item_id} mapping."""
    ref_path = emotion_dir / REFERENCE_FILENAME
    if not ref_path.exists():
        raise FileNotFoundError(f"No reference.csv at {ref_path}")

    df = pd.read_csv(ref_path)
    return dict(zip(df["sentences"].astype(str), df["item_id"].astype(str)))


def apply_reference(csv_path: Path) -> None:
    """Add item_id column to a CSV by matching sentences against reference.csv."""
    emotion_dir = csv_path.parent
    ref_map = load_reference(emotion_dir)

    df = pd.read_csv(csv_path)
    if "sentences" not in df.columns:
        raise ValueError(f"CSV {csv_path} missing 'sentences' column")

    # Skip if already has item_id
    if "item_id" in df.columns:
        return

    ids = []
    missing = 0
    for sentence in df["sentences"].astype(str):
        item_id = ref_map.get(sentence)
        if item_id is None:
            missing += 1
        ids.append(item_id)

    df.insert(0, "item_id", ids)
    df.to_csv(csv_path, index=False)

    if missing:
        logger.warning(f"{missing}/{len(df)} sentences in {csv_path.name} not found in reference.csv")
    logger.info(f"Added item_id to {csv_path} ({len(df) - missing}/{len(df)} matched)")


def ensure_reference(emotion_dir: Path, first_expert: str) -> None:
    """Ensure reference.csv exists for an emotion directory, creating from first expert if needed."""
    ref_path = emotion_dir / REFERENCE_FILENAME
    if ref_path.exists():
        return

    source_csv = emotion_dir / f"{first_expert}.csv"
    if not source_csv.exists():
        logger.warning(f"Cannot create reference: {source_csv} not found")
        return

    create_reference(source_csv)
    # Apply item_ids to all CSVs in the directory
    for csv_file in emotion_dir.glob("*.csv"):
        if csv_file.name == REFERENCE_FILENAME:
            continue
        apply_reference(csv_file)


def compute_median(emotion_dir: Path) -> pd.DataFrame:
    """Load all expert*.csv for an emotion and compute per-item median score.

    Returns a DataFrame with columns: item_id, sentences, median_score.
    """
    pattern = str(emotion_dir / "expert[0-9]*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No expert[0-9]*.csv files found at {pattern}")

    dfs = [pd.read_csv(f) for f in files]
    score_matrix = pd.DataFrame(
        {f"e{i}": df.set_index("item_id")["score"] for i, df in enumerate(dfs)}
    )
    medians = score_matrix.median(axis=1).round().astype(int)

    ref = dfs[0].set_index("item_id")[["sentences"]]
    result = ref.copy()
    result["median_score"] = medians
    return result.reset_index()


def ensure_median(emotion_dir: Path) -> Path:
    """Ensure median.csv exists, creating from expert CSVs if needed. Returns path."""
    median_path = emotion_dir / MEDIAN_FILENAME
    if median_path.exists():
        return median_path

    df = compute_median(emotion_dir)
    df.to_csv(median_path, index=False)
    logger.info(f"Created {median_path} with {len(df)} items")
    return median_path

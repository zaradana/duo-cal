# src/figures/dataset_stats.py
"""Figure 2: Dataset statistics — examples per emotion + intensity histogram."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, DOUBLE_COL


def load_dataset_counts(data_dir: Path, emotions: list[str]) -> dict[str, int]:
    """Count examples per emotion from reference.csv or first expert CSV."""
    counts = {}
    for emotion in emotions:
        emotion_dir = data_dir / emotion
        ref = emotion_dir / "reference.csv"
        if ref.exists():
            df = pd.read_csv(ref)
            counts[emotion] = len(df)
        else:
            # Fall back to first expert CSV
            expert_csvs = sorted(emotion_dir.glob("expert*.csv"))
            if expert_csvs:
                df = pd.read_csv(expert_csvs[0])
                counts[emotion] = len(df)
    return counts


def load_score_distribution(
    data_dir: Path,
    emotions: list[str],
    label_min: int = 1,
    label_max: int = 10,
) -> dict[int, int]:
    """Aggregate score distribution across emotions from expert CSVs."""
    score_counts: dict[int, int] = {i: 0 for i in range(label_min, label_max + 1)}
    for emotion in emotions:
        emotion_dir = data_dir / emotion
        for csv_path in sorted(emotion_dir.glob("expert*.csv")):
            df = pd.read_csv(csv_path)
            if "score" in df.columns:
                col = "score"
            elif "scores" in df.columns:
                col = "scores"
            else:
                raise ValueError(f"No 'score' or 'scores' column in {csv_path}")

            for val in df[col]:
                score = int(val)
                if label_min <= score <= label_max:
                    score_counts[score] = score_counts.get(score, 0) + 1
    return score_counts


def plot_dataset_stats(
    data_dir: Path,
    emotions: list[str],
    label_min: int = 1,
    label_max: int = 10,
) -> Figure:
    """Create two-panel dataset statistics figure."""
    apply_neurips_style()
    colors = get_color_palette(len(emotions))
    fig, (ax_bar, ax_hist) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.5))

    counts = load_dataset_counts(data_dir, emotions)
    names = list(counts.keys())
    values = list(counts.values())
    bars = ax_bar.bar(range(len(names)), values, color=colors[: len(names)])
    ax_bar.set_xticks(range(len(names)))
    ax_bar.set_xticklabels(names, rotation=45, ha="right")
    ax_bar.set_ylabel("Number of examples")
    ax_bar.set_title("(A) Examples per emotion")

    score_dist = load_score_distribution(data_dir, emotions, label_min, label_max)
    scores = sorted(score_dist.keys())
    freq = [score_dist[s] for s in scores]
    ax_hist.bar(scores, freq, color="#0072B2", edgecolor="white")
    ax_hist.set_xlabel("Intensity score")
    ax_hist.set_ylabel("Frequency")
    ax_hist.set_title("(B) Score distribution")
    ax_hist.set_xticks(scores)

    return fig

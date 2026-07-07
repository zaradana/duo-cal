# src/figures/topic_distribution.py
"""Per-emotion topic distribution figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.figures.styles import apply_neurips_style, get_color_palette, SINGLE_COL


def load_topic_counts(topics_csv: Path) -> dict[str, int]:
    """Count topic occurrences from a topics.csv file (multi-label, semicolon-separated)."""
    df = pd.read_csv(topics_csv)
    counts: dict[str, int] = {}
    for topics_str in df["topics"].dropna():
        for topic in topics_str.split(";"):
            topic = topic.strip()
            if topic:
                counts[topic] = counts.get(topic, 0) + 1
    return counts


def plot_topic_distribution(topics_csv: Path, emotion: str) -> Figure:
    """Horizontal bar chart of topic counts for a single emotion."""
    apply_neurips_style()
    counts = load_topic_counts(topics_csv)
    sorted_topics = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    names = [t[0] for t in sorted_topics]
    values = [t[1] for t in sorted_topics]
    colors = get_color_palette(len(names))

    fig, ax = plt.subplots(figsize=(SINGLE_COL, max(2.5, len(names) * 0.35)))
    ax.barh(range(len(names)), values, color=colors[:len(names)])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Number of sentences")
    ax.set_title(f"Topic distribution — {emotion}")

    return fig

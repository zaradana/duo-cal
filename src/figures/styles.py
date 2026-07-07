"""NeurIPS-ready matplotlib styles and helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# NeurIPS column widths in inches
SINGLE_COL = 5.5
DOUBLE_COL = 11.5

# Colorblind-safe palette (Okabe-Ito)
_OKABE_ITO = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#CC79A7",  # pink
    "#000000",  # black
]


def apply_neurips_style() -> None:
    """Apply NeurIPS-compatible matplotlib rcParams."""
    plt.rcParams.update({
        "figure.figsize": (SINGLE_COL, 3.5),
        "figure.dpi": 150,
        "font.size": 10,
        "font.family": "serif",
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def get_color_palette(n: int) -> list[str]:
    """Return n colors from a colorblind-safe palette."""
    if n <= len(_OKABE_ITO):
        return _OKABE_ITO[:n]
    # Extend with tab20 for >8 models
    cmap = matplotlib.colormaps["tab20"]
    return [cmap(i / n) for i in range(n)]


def prefix_lookup(d: dict, key: str, average_numeric: bool = True) -> dict | None:
    """Look up a key in a dict, falling back to prefix match.

    If exact match fails, finds all entries whose key starts with `key + "/"`.
    When average_numeric is True and multiple entries match, averages numeric values.
    Returns None if no match found.
    """
    if key in d:
        return d[key]
    matches = [v for k, v in d.items() if k.startswith(key + "/")]
    if not matches:
        return None
    if len(matches) == 1 or not average_numeric:
        return matches[0]
    # Average numeric values across matches
    result = {}
    all_keys = set()
    for m in matches:
        if isinstance(m, dict):
            all_keys.update(m.keys())
    for k in all_keys:
        vals = [m[k] for m in matches if isinstance(m, dict) and k in m and isinstance(m[k], (int, float))]
        if vals:
            result[k] = sum(vals) / len(vals)
    return result if result else matches[0]


def metrics_lookup(d: dict, objective: str, learning_mode: str | None) -> dict | None:
    """Look up a metrics row trying both slash and underscore key formats.

    Handles both correct format ('objective/mode') and corrupted runs
    where mode_suffix was underscore-joined ('objective_mode').
    """
    if learning_mode:
        # Slash format: temperature/rps/soft/zero
        slash_key = f"{objective}/{learning_mode}"
        if slash_key in d:
            return d[slash_key]
        # Underscore format: temperature/rps/soft_zero
        parts = objective.split("/")
        parts[-1] = f"{parts[-1]}_{learning_mode}"
        underscore_key = "/".join(parts)
        if underscore_key in d:
            return d[underscore_key]
        # Single-segment underscore: uncalibrated_zero
        flat_key = f"{objective}_{learning_mode}"
        if flat_key in d:
            return d[flat_key]
    # Plain key (no mode)
    if objective in d:
        return d[objective]
    return None


def save_figure(
    fig: Figure,
    path: Path | str,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Save figure in multiple formats. Returns list of saved paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi)
        saved.append(out)
    return saved

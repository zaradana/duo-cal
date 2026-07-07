# src/cli/emotion_correlation.py
"""Compute median scores and inter-emotion correlation metrics for grouped emotions."""
from __future__ import annotations

import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from src.core.logger import get_logger
from src.evaluation.agreement import krippendorff_alpha_ordinal

logger = get_logger(__name__)

GROUPS = {
    "sadness_depression": {
        "dir": "sadness_depression",
        "score_columns": ["sadness_score", "depression_score"],
    },
    "anxiety_stress": {
        "dir": "anxiety_stress",
        "score_columns": ["anxiety_score", "stress_score"],
    },
    "optimism_hopelessness_helplessness_despair": {
        "dir": "optimism_hopelessness_helplessness_despair",
        "score_columns": [
            "despair_score",
            "optimism_score",
            "hopelessness_score",
            "helplessness_score",
        ],
    },
}


def _compute_median(data_dir: Path, group_cfg: dict) -> pd.DataFrame:
    """Read expert CSVs, compute per-item median for each score column, round to int."""
    group_dir = data_dir / group_cfg["dir"]
    expert_files = sorted(group_dir.glob("expert*.csv"))
    if not expert_files:
        raise FileNotFoundError(f"No expert CSVs found in {group_dir}")

    frames = [pd.read_csv(f) for f in expert_files]
    score_cols = group_cfg["score_columns"]

    # Use first expert's non-score columns as the base
    base = frames[0][["item_id", "sentences"]].copy()

    for col in score_cols:
        stacked = np.column_stack([df[col].values for df in frames if col in df.columns])
        base[col] = np.round(np.nanmedian(stacked, axis=1)).astype(int)

    return base


def _spearman_matrix(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Compute pairwise Spearman correlation matrix."""
    n = len(score_cols)
    matrix = np.ones((n, n))
    for i, j in combinations(range(n), 2):
        rho, _ = stats.spearmanr(df[score_cols[i]], df[score_cols[j]])
        matrix[i, j] = rho
        matrix[j, i] = rho
    return pd.DataFrame(matrix, index=score_cols, columns=score_cols)


def _krippendorff_pairwise(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Compute Krippendorff's alpha for each emotion pair (treating them as two 'raters')."""
    n = len(score_cols)
    matrix = np.full((n, n), np.nan)
    for i in range(n):
        matrix[i, i] = 1.0
    for i, j in combinations(range(n), 2):
        ratings = np.column_stack([df[score_cols[i]].values, df[score_cols[j]].values]).astype(float)
        alpha = krippendorff_alpha_ordinal(ratings)
        matrix[i, j] = alpha
        matrix[j, i] = alpha
    return pd.DataFrame(matrix, index=score_cols, columns=score_cols)


def _cronbach_alpha(df: pd.DataFrame, score_cols: list[str]) -> float:
    """Compute Cronbach's alpha for the set of score columns."""
    items = df[score_cols].values.astype(float)
    n_items = len(score_cols)
    if n_items < 2:
        return float("nan")
    item_vars = items.var(axis=0, ddof=1)
    total_var = items.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return 0.0
    return (n_items / (n_items - 1)) * (1 - item_vars.sum() / total_var)


def _format_pair(col_a: str, col_b: str) -> str:
    """Short label like 'sadness vs depression'."""
    return f"{col_a.removesuffix('_score')} vs {col_b.removesuffix('_score')}"


def cmd_emotion_correlation(args) -> None:
    data_dir = Path(args.data_dir)
    groups_to_run = GROUPS if args.group == "all" else {args.group: GROUPS[args.group]}

    for group_name, group_cfg in groups_to_run.items():
        score_cols = group_cfg["score_columns"]
        group_dir = data_dir / group_cfg["dir"]

        # 1. Compute and save median.csv
        median_df = _compute_median(data_dir, group_cfg)
        median_path = group_dir / "median.csv"
        median_df.to_csv(median_path, index=False)

        # 2. Compute metrics
        spearman = _spearman_matrix(median_df, score_cols)
        kripp = _krippendorff_pairwise(median_df, score_cols)
        cronbach = _cronbach_alpha(median_df, score_cols)

        # 3. Build results dict
        pairs = {}
        for a, b in combinations(score_cols, 2):
            pairs[_format_pair(a, b)] = {
                "spearman_rho": round(float(spearman.loc[a, b]), 3),
                "krippendorff_alpha": round(float(kripp.loc[a, b]), 3),
            }

        results = {
            "group": group_name,
            "n_items": len(median_df),
            "emotions": [c.removesuffix("_score") for c in score_cols],
            "pairwise": pairs,
            "cronbach_alpha": round(cronbach, 3),
        }

        # 4. Save JSON
        json_path = group_dir / "correlation_metrics.json"
        json_path.write_text(json.dumps(results, indent=2) + "\n")

        logger.info("Wrote %s and %s", median_path, json_path)

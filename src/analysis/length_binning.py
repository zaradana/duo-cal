"""Length-based binning for sentence-level analysis."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.logger import get_logger
from src.evaluation.losses import ranked_probability_score

logger = get_logger(__name__)



def compute_length_bins(sentences: list[str]) -> list[str]:
    """Assign each sentence to a word-count tercile bin."""
    n_bins = 3
    labels = ["Short", "Medium", "Long"]
    if len(sentences) == 0:
        return []
    word_counts = np.array([len(s.split()) for s in sentences])
    if len(set(word_counts)) == 1:
        return [labels[0]] * len(sentences)
    thresholds = np.percentile(word_counts, np.linspace(0, 100, n_bins + 1)[1:-1])
    bins = []
    for wc in word_counts:
        assigned = labels[-1]
        for i, t in enumerate(thresholds):
            if wc <= t:
                assigned = labels[i]
                break
        bins.append(assigned)
    return bins


def load_length_data(
    predictions_path: Path,
    reference_path: Path,
    objective: str = "rps",
    learning_mode: str | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load per-bin per-model metrics for length analysis.

    Returns:
        {model: {bin_label: {mae, rps, mean_top_prob, mean_ordinal_variance, count}}}
    """
    # Load reference for sentence text
    ref_df = pd.read_csv(reference_path)
    id_to_sentence = dict(zip(ref_df["item_id"].astype(str), ref_df["sentences"].astype(str)))

    # Load predictions
    records = []
    with open(predictions_path) as f:
        for line in f:
            rec = json.loads(line)
            if objective is not None and rec.get("calibration_objective") != objective:
                continue
            if learning_mode is not None and rec.get("learning_mode") != learning_mode:
                continue
            sentence = id_to_sentence.get(rec["item_id"])
            if sentence is None:
                continue
            rec["sentence"] = sentence
            records.append(rec)

    if not records:
        return {}

    # Use unique items for binning (same sentence appears once per model)
    unique_items: dict[str, str] = {}
    for r in records:
        if r["item_id"] not in unique_items:
            unique_items[r["item_id"]] = r["sentence"]
    unique_sentences = list(unique_items.values())
    unique_ids = list(unique_items.keys())
    bins = compute_length_bins(unique_sentences)
    id_to_bin = dict(zip(unique_ids, bins))

    # Accumulate per model per bin
    accum: dict[str, dict[str, dict[str, list]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for rec in records:
        model = rec["model"]
        bin_label = id_to_bin.get(rec["item_id"])
        if bin_label is None:
            continue

        accum[model][bin_label]["count"].append(1)

        pred = rec.get("pred_median")
        true = rec.get("expert_hard_target")
        if pred is not None and true is not None:
            accum[model][bin_label]["abs_error"].append(abs(pred - true))

        pred_dist = rec.get("pred_distribution")
        true = rec.get("expert_hard_target")
        if pred_dist and true is not None:
            hard_target = np.zeros(len(pred_dist), dtype=float)
            hard_target[int(true) - 1] = 1.0
            accum[model][bin_label]["rps"].append(
                ranked_probability_score(np.array(pred_dist, dtype=float), hard_target)
            )

        if "top_prob" in rec:
            accum[model][bin_label]["top_prob"].append(rec["top_prob"])
        if "ordinal_variance" in rec:
            accum[model][bin_label]["ordinal_variance"].append(rec["ordinal_variance"])

    # Aggregate
    result: dict[str, dict[str, dict[str, float]]] = {}
    for model, bins_data in accum.items():
        result[model] = {}
        for bin_label, metrics in bins_data.items():
            entry: dict[str, float] = {"count": len(metrics.get("count", []))}
            if metrics["abs_error"]:
                entry["mae"] = float(np.mean(metrics["abs_error"]))
            if metrics["rps"]:
                entry["rps"] = float(np.mean(metrics["rps"]))
            if metrics["top_prob"]:
                entry["mean_top_prob"] = float(np.mean(metrics["top_prob"]))
            if metrics["ordinal_variance"]:
                entry["mean_ordinal_variance"] = float(np.mean(metrics["ordinal_variance"]))
            result[model][bin_label] = entry

    return result


def _compute_pair_metrics(
    preds: list[int],
    trues: list[int],
    label_min: int,
    label_max: int,
) -> dict[str, float | None]:
    """Compute kappa, spearman_rho, alpha for a single list of (pred, true) pairs."""
    from src.evaluation.agreement import (
        krippendorff_alpha_ordinal,
        spearman_with_ci,
        weighted_cohen_kappa,
    )

    result: dict[str, float | None] = {}
    try:
        result["kappa"] = weighted_cohen_kappa(preds, trues, label_min, label_max)
    except Exception:
        result["kappa"] = None
    try:
        sp = spearman_with_ci(preds, trues)
        result["spearman_rho"] = sp["rho"]
    except Exception:
        result["spearman_rho"] = None
    try:
        ratings = np.column_stack([preds, trues]).astype(float)
        result["alpha"] = krippendorff_alpha_ordinal(ratings)
    except Exception:
        result["alpha"] = None
    return result


def load_length_agreement_data(
    predictions_path: Path,
    reference_path: Path,
    expert_paths: list[Path],
    objective: str = "rps",
    label_min: int = 1,
    label_max: int = 10,
    learning_mode: str | None = None,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Compute per-bin agreement metrics for each model vs expert consensus.

    Also computes expert-expert metrics per bin when 2+ expert_paths are provided.

    Returns:
        {
            model_name: {"Short": {"kappa": v, "spearman_rho": v, "alpha": v}, ...},
            ...
            "expert_expert": {"Short": {"kappa": v, ...}, ...},
        }
    """
    # Load reference for sentence → bin mapping
    ref_df = pd.read_csv(reference_path)
    id_to_sentence = dict(zip(ref_df["item_id"].astype(str), ref_df["sentences"].astype(str)))

    # Compute bins from all known items
    all_ids = list(id_to_sentence.keys())
    all_sentences = list(id_to_sentence.values())
    bins = compute_length_bins(all_sentences)
    id_to_bin = dict(zip(all_ids, bins))

    # Load predictions (only matching objective, only items in reference)
    model_pairs: dict[str, dict[str, list[tuple[int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with open(predictions_path) as f:
        for line in f:
            rec = json.loads(line)
            if objective is not None and rec.get("calibration_objective") != objective:
                continue
            if learning_mode is not None and rec.get("learning_mode") != learning_mode:
                continue
            item_id = rec["item_id"]
            bin_label = id_to_bin.get(item_id)
            if bin_label is None:
                continue
            pred = rec.get("pred_median")
            true = rec.get("expert_hard_target")
            if pred is None or true is None:
                continue
            model_pairs[rec["model"]][bin_label].append((int(pred), int(true)))

    _none_metrics = {"kappa": None, "spearman_rho": None, "alpha": None}

    # Compute per-bin metrics for each model
    result: dict[str, dict[str, dict[str, float | None]]] = {}
    for model, bins_data in model_pairs.items():
        result[model] = {}
        for bin_label in ["Short", "Medium", "Long"]:
            pairs = bins_data.get(bin_label, [])
            if len(pairs) < 3:
                result[model][bin_label] = dict(_none_metrics)
                continue
            preds = [p[0] for p in pairs]
            trues = [p[1] for p in pairs]
            result[model][bin_label] = _compute_pair_metrics(preds, trues, label_min, label_max)

    # Expert-expert metrics per bin (requires 2+ expert CSVs)
    _none_bins = {b: dict(_none_metrics) for b in ["Short", "Medium", "Long"]}
    if len(expert_paths) >= 2:
        expert_dfs = []
        for ep in expert_paths[:2]:
            if ep.exists():
                expert_dfs.append(pd.read_csv(ep))
        if len(expert_dfs) == 2:
            df1, df2 = expert_dfs
            if "item_id" not in df1.columns or "item_id" not in df2.columns:
                logger.warning("Expert CSV missing item_id column, skipping expert-expert metrics")
                result["expert_expert"] = _none_bins
                return result
            df1 = df1.rename(columns={df1.columns[-1]: "score1"})
            df2 = df2.rename(columns={df2.columns[-1]: "score2"})
            merged = df1.merge(df2, on="item_id", suffixes=("", "_2"))
            merged["bin"] = merged["item_id"].astype(str).map(id_to_bin)
            merged = merged.dropna(subset=["bin"])
            ee: dict[str, dict[str, float | None]] = {}
            for bin_label in ["Short", "Medium", "Long"]:
                sub = merged[merged["bin"] == bin_label]
                if len(sub) < 3:
                    ee[bin_label] = dict(_none_metrics)
                else:
                    ee[bin_label] = _compute_pair_metrics(
                        sub["score1"].astype(int).tolist(),
                        sub["score2"].astype(int).tolist(),
                        label_min, label_max,
                    )
            result["expert_expert"] = ee
        else:
            result["expert_expert"] = _none_bins
    else:
        result["expert_expert"] = _none_bins

    return result

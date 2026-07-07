# src/agreement.py
"""Agreement metrics: kappa, spearman, alpha for pairs of hard label lists."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy import stats

def weighted_cohen_kappa(
    a: list[int],
    b: list[int],
    label_min: int,
    label_max: int,
    weights: str = "quadratic",
) -> float:
    """Weighted Cohen's kappa for ordinal data."""
    k = label_max - label_min + 1
    observed = np.zeros((k, k))
    for ai, bi in zip(a, b):
        observed[ai - label_min][bi - label_min] += 1
    n = observed.sum()
    if n == 0:
        return 0.0
    observed /= n

    row_marginals = observed.sum(axis=1)
    col_marginals = observed.sum(axis=0)
    expected = np.outer(row_marginals, col_marginals)

    w = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if weights == "quadratic":
                w[i][j] = ((i - j) / (k - 1)) ** 2
            else:
                w[i][j] = abs(i - j) / (k - 1)

    num = np.sum(w * observed)
    den = np.sum(w * expected)
    if den == 0:
        return 1.0
    return 1.0 - num / den


def spearman_with_ci(
    a: list[int | float],
    b: list[int | float],
    alpha: float = 0.05,
) -> dict:
    """Spearman rho with Fisher z-transform CI."""
    rho, pvalue = stats.spearmanr(a, b)
    n = len(a)

    result = {"rho": float(rho), "p_value": float(pvalue)}

    if n <= 3 or abs(rho) >= 1.0:
        result["ci_lower"] = float(rho)
        result["ci_upper"] = float(rho)
        return result

    z = 0.5 * math.log((1 + rho) / (1 - rho))
    se = 1.0 / math.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    z_lo = z - z_crit * se
    z_hi = z + z_crit * se

    result["ci_lower"] = (math.exp(2 * z_lo) - 1) / (math.exp(2 * z_lo) + 1)
    result["ci_upper"] = (math.exp(2 * z_hi) - 1) / (math.exp(2 * z_hi) + 1)
    return result


def krippendorff_alpha_ordinal(ratings_matrix: np.ndarray) -> float:
    """Krippendorff's alpha with ordinal distance function.

    Args:
        ratings_matrix: (n_items, n_raters) with NaN for missing.
    """
    n_items, n_raters = ratings_matrix.shape

    all_values = sorted(set(v for v in ratings_matrix.flatten() if not np.isnan(v)))
    if len(all_values) <= 1:
        return 1.0

    val_to_rank = {v: i for i, v in enumerate(all_values)}
    q = len(all_values)

    freq = np.zeros(q)
    total_pairs = 0
    for i in range(n_items):
        vals = [v for v in ratings_matrix[i] if not np.isnan(v)]
        for v in vals:
            freq[val_to_rank[v]] += 1
        m = len(vals)
        if m >= 2:
            total_pairs += m * (m - 1)

    if total_pairs == 0:
        return 0.0

    n_total = freq.sum()

    def ordinal_distance_sq(c: int, k: int) -> float:
        if c > k:
            c, k = k, c
        cum = sum(freq[g] for g in range(c, k + 1)) - (freq[c] + freq[k]) / 2
        return cum * cum

    d_o = 0.0
    for i in range(n_items):
        vals = [v for v in ratings_matrix[i] if not np.isnan(v)]
        m = len(vals)
        if m < 2:
            continue
        for a_idx in range(m):
            for b_idx in range(a_idx + 1, m):
                c = val_to_rank[vals[a_idx]]
                k = val_to_rank[vals[b_idx]]
                d_o += ordinal_distance_sq(c, k)
    d_o = d_o * 2 / total_pairs

    d_e = 0.0
    for c in range(q):
        for k in range(c + 1, q):
            d_e += freq[c] * freq[k] * ordinal_distance_sq(c, k)
    d_e = d_e * 2 / (n_total * (n_total - 1))

    if d_e == 0:
        return 1.0

    return 1.0 - d_o / d_e


# ---------------------------------------------------------------------------
# Core: agreement between two hard-label lists
# ---------------------------------------------------------------------------

def agreement_pair(
    a: list[int],
    b: list[int],
    label_min: int,
    label_max: int,
    alpha_matrix: np.ndarray | None = None,
) -> dict:
    """Kappa, Spearman rho, Krippendorff alpha for a pair of hard label lists.

    Args:
        alpha_matrix: optional custom rater matrix for alpha computation.
            When provided, alpha reflects the full rater pool (e.g. experts + model)
            rather than just the two label lists.

    Returns flat dict:
        kappa, spearman_rho, spearman_p_value, alpha, spearman_ci
    """
    kappa = weighted_cohen_kappa(a, b, label_min, label_max)
    sp = spearman_with_ci(a, b)

    if alpha_matrix is None:
        alpha_matrix = np.array([a, b], dtype=float).T
    alpha = krippendorff_alpha_ordinal(alpha_matrix)

    result: dict = {
        "kappa": kappa,
        "spearman_rho": sp["rho"],
        "spearman_p_value": sp["p_value"],
        "alpha": alpha,
        "spearman_ci": (sp["ci_lower"], sp["ci_upper"]),
    }

    return result


# ---------------------------------------------------------------------------
# Four high-level pairs
# ---------------------------------------------------------------------------

def expert_expert_agreement(
    ratings: np.ndarray,
    label_min: int,
    label_max: int,
) -> dict:
    """Agreement among experts: alpha over all, mean pairwise kappa and spearman."""
    complete_mask = ~np.isnan(ratings).any(axis=1)
    complete_ratings = ratings[complete_mask]
    if len(complete_ratings) < 2:
        return {"kappa": 0.0, "spearman_rho": 0.0, "alpha": 0.0}

    n_experts = complete_ratings.shape[1]
    alpha = krippendorff_alpha_ordinal(complete_ratings)

    kappas = []
    rhos = []
    for i, j in combinations(range(n_experts), 2):
        a = [int(v) for v in complete_ratings[:, i]]
        b = [int(v) for v in complete_ratings[:, j]]
        kappas.append(weighted_cohen_kappa(a, b, label_min, label_max))
        rho, _ = stats.spearmanr(a, b)
        rhos.append(float(rho))

    result: dict = {
        "kappa": float(np.mean(kappas)) if kappas else 0.0,
        "spearman_rho": float(np.mean(rhos)) if rhos else 0.0,
        "spearman_p_value": 0.0,  # not meaningful for mean pairwise
        "alpha": alpha,
    }

    return result


def expert_model_agreement(
    expert_ratings: np.ndarray,
    model_predictions: list[int],
    label_min: int,
    label_max: int,
) -> dict:
    """Model vs expert consensus. Alpha over [experts + model] matrix."""
    consensus = [int(np.nanmedian(expert_ratings[i])) for i in range(expert_ratings.shape[0])]
    model_col = np.array(model_predictions, dtype=float).reshape(-1, 1)
    full_matrix = np.hstack([expert_ratings.astype(float), model_col])

    return agreement_pair(
        model_predictions, consensus,
        label_min, label_max, alpha_matrix=full_matrix,
    )


def crowd_model_agreement(
    crowd_ratings: np.ndarray,
    model_predictions: list[int],
    label_min: int,
    label_max: int,
) -> dict:
    """Model vs crowd consensus. Alpha over [crowd + model] matrix."""
    # Filter out rows where all crowd ratings are NaN (e.g. pooled items without crowd)
    valid = ~np.all(np.isnan(crowd_ratings), axis=1)
    crowd_ratings = crowd_ratings[valid]
    model_predictions = [p for p, v in zip(model_predictions, valid) if v]
    if len(crowd_ratings) == 0:
        return {}
    crowd_consensus = [int(np.nanmedian(crowd_ratings[i])) for i in range(crowd_ratings.shape[0])]
    model_col = np.array(model_predictions, dtype=float).reshape(-1, 1)
    full_matrix = np.hstack([crowd_ratings.astype(float), model_col])

    return agreement_pair(
        model_predictions, crowd_consensus,
        label_min, label_max, alpha_matrix=full_matrix,
    )


def crowd_expert_agreement(
    crowd_ratings: np.ndarray,
    expert_ratings: np.ndarray,
    label_min: int,
    label_max: int,
) -> dict:
    """Crowd consensus vs expert consensus. Alpha over [crowd + expert] matrix."""
    # Filter out rows where all crowd ratings are NaN (e.g. pooled items without crowd)
    valid = ~np.all(np.isnan(crowd_ratings), axis=1)
    crowd_ratings = crowd_ratings[valid]
    expert_ratings = expert_ratings[valid]
    if len(crowd_ratings) == 0:
        return {}
    crowd_consensus = [int(np.nanmedian(crowd_ratings[i])) for i in range(crowd_ratings.shape[0])]
    expert_consensus = [int(np.nanmedian(expert_ratings[i])) for i in range(expert_ratings.shape[0])]
    full_matrix = np.hstack([crowd_ratings.astype(float), expert_ratings.astype(float)])
    return agreement_pair(
        crowd_consensus, expert_consensus,
        label_min, label_max, alpha_matrix=full_matrix,
    )

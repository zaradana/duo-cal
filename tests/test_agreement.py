# tests/test_agreement.py
import numpy as np


# --- Core metric tests ---

def test_weighted_kappa_perfect():
    from src.evaluation.agreement import weighted_cohen_kappa
    a = [1, 2, 3, 4, 5]
    b = [1, 2, 3, 4, 5]
    assert weighted_cohen_kappa(a, b, label_min=1, label_max=5) == 1.0


def test_weighted_kappa_imperfect():
    from src.evaluation.agreement import weighted_cohen_kappa
    a = [1, 2, 3, 4, 5]
    b = [1, 2, 3, 3, 4]
    kappa = weighted_cohen_kappa(a, b, label_min=1, label_max=5)
    assert 0.0 < kappa < 1.0


def test_spearman():
    from src.evaluation.agreement import spearman_with_ci
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    result = spearman_with_ci(a, b)
    assert abs(result["rho"] - 1.0) < 1e-6
    assert result["ci_lower"] <= result["rho"] <= result["ci_upper"]


def test_spearman_fisher_ci():
    from src.evaluation.agreement import spearman_with_ci
    rng = np.random.RandomState(42)
    a = rng.randint(1, 11, size=50).tolist()
    b = [x + rng.randint(-1, 2) for x in a]
    result = spearman_with_ci(a, b)
    assert result["ci_lower"] < result["rho"] < result["ci_upper"]


def test_spearman_small_n():
    from src.evaluation.agreement import spearman_with_ci
    a = [1, 2, 3]
    b = [1, 2, 3]
    result = spearman_with_ci(a, b)
    assert abs(result["rho"] - 1.0) < 1e-6
    assert result["ci_lower"] == result["rho"]
    assert result["ci_upper"] == result["rho"]
    assert not np.isnan(result["ci_lower"])


def test_spearman_always_has_ci():
    from src.evaluation.agreement import spearman_with_ci
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    result = spearman_with_ci(a, b)
    assert "rho" in result
    assert "p_value" in result
    assert "ci_lower" in result
    assert "ci_upper" in result


def test_krippendorff_alpha_perfect():
    from src.evaluation.agreement import krippendorff_alpha_ordinal
    matrix = np.array([
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
    ], dtype=float)
    alpha = krippendorff_alpha_ordinal(matrix)
    assert abs(alpha - 1.0) < 1e-6


def test_krippendorff_alpha_with_missing():
    from src.evaluation.agreement import krippendorff_alpha_ordinal
    matrix = np.array([
        [1, 1, np.nan],
        [2, 2, 2],
        [3, np.nan, 3],
        [4, 4, 4],
    ], dtype=float)
    alpha = krippendorff_alpha_ordinal(matrix)
    assert -1.0 <= alpha <= 1.0


# --- agreement_pair tests ---

def test_agreement_pair_flat_output():
    from src.evaluation.agreement import agreement_pair
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    result = agreement_pair(a, b, label_min=1, label_max=10)
    assert result["kappa"] == 1.0
    assert abs(result["spearman_rho"] - 1.0) < 1e-6
    assert "spearman_p_value" in result
    assert abs(result["alpha"] - 1.0) < 1e-6
    # Fisher CI present by default
    assert "spearman_ci" in result


def test_agreement_pair_no_ci_except_spearman():
    from src.evaluation.agreement import agreement_pair
    a = [1, 2, 3, 4, 5]
    b = [1, 2, 3, 4, 5]
    result = agreement_pair(a, b, label_min=1, label_max=5)
    assert "kappa_ci" not in result
    assert "alpha_ci" not in result
    assert "spearman_ci" in result


def test_agreement_pair_always_has_spearman_ci():
    from src.evaluation.agreement import agreement_pair
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    result = agreement_pair(a, b, label_min=1, label_max=10)
    assert "spearman_rho" in result
    assert "spearman_ci" in result


# --- Four high-level pairs ---

def test_expert_expert_agreement():
    from src.evaluation.agreement import expert_expert_agreement
    rng = np.random.RandomState(42)
    ratings = rng.randint(1, 11, size=(20, 3))
    result = expert_expert_agreement(ratings, label_min=1, label_max=10)
    assert "alpha" in result
    assert "kappa" in result
    assert "spearman_rho" in result
    assert "icc" not in result


def test_expert_expert_agreement_with_nan():
    from src.evaluation.agreement import expert_expert_agreement
    ratings = np.array([
        [1.0, 2.0, np.nan],
        [3.0, 3.0, 3.0],
        [5.0, np.nan, 5.0],
        [4.0, 4.0, 4.0],
    ])
    result = expert_expert_agreement(ratings, label_min=1, label_max=5)
    assert "alpha" in result


def test_expert_model_agreement():
    from src.evaluation.agreement import expert_model_agreement
    rng = np.random.RandomState(42)
    expert_ratings = rng.randint(1, 11, size=(20, 3))
    model_preds = rng.randint(1, 11, size=20).tolist()
    result = expert_model_agreement(expert_ratings, model_preds, label_min=1, label_max=10)
    assert "kappa" in result
    assert "spearman_rho" in result
    assert "alpha" in result
    assert "icc" not in result


def test_expert_model_agreement_with_nan():
    from src.evaluation.agreement import expert_model_agreement
    expert_ratings = np.array([
        [5.0, np.nan],
        [3.0, 4.0],
        [7.0, 7.0],
    ])
    model_preds = [5, 4, 7]
    result = expert_model_agreement(expert_ratings, model_preds, label_min=1, label_max=10)
    assert "kappa" in result


def test_expert_model_agreement_has_spearman_ci():
    from src.evaluation.agreement import expert_model_agreement
    rng = np.random.RandomState(42)
    expert_ratings = rng.randint(1, 11, size=(20, 3))
    model_preds = rng.randint(1, 11, size=20).tolist()
    result = expert_model_agreement(expert_ratings, model_preds,
                                     label_min=1, label_max=10)
    assert "spearman_rho" in result
    assert "spearman_ci" in result


def test_crowd_model_agreement():
    from src.evaluation.agreement import crowd_model_agreement
    rng = np.random.RandomState(42)
    crowd_ratings = rng.randint(1, 11, size=(20, 5))
    model_preds = rng.randint(1, 11, size=20).tolist()
    result = crowd_model_agreement(crowd_ratings, model_preds, label_min=1, label_max=10)
    assert "kappa" in result
    assert "spearman_rho" in result
    assert "alpha" in result
    assert "icc" not in result


def test_crowd_expert_agreement():
    from src.evaluation.agreement import crowd_expert_agreement
    rng = np.random.RandomState(42)
    crowd_ratings = rng.randint(1, 11, size=(20, 5))
    expert_ratings = rng.randint(1, 11, size=(20, 3))
    result = crowd_expert_agreement(crowd_ratings, expert_ratings, label_min=1, label_max=10)
    assert "kappa" in result
    assert "spearman_rho" in result
    assert "alpha" in result
    assert "icc" not in result


def test_expert_expert_agreement_early_return():
    from src.evaluation.agreement import expert_expert_agreement
    # Only 1 complete item — triggers early return
    ratings = np.array([[1.0, np.nan]], dtype=float)
    result = expert_expert_agreement(ratings, label_min=1, label_max=10)
    assert result["kappa"] == 0.0

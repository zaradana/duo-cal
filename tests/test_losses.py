# tests/test_losses.py
import numpy as np


def test_rps_single():
    from src.evaluation.losses import ranked_probability_score
    p = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert ranked_probability_score(p, q) == 0.0


def test_rps_distance_matters():
    from src.evaluation.losses import ranked_probability_score
    q = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    p_near = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    p_far = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert ranked_probability_score(p_near, q) < ranked_probability_score(p_far, q)


def test_wasserstein1_single():
    from src.evaluation.losses import wasserstein_1
    p = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert wasserstein_1(p, q) == 0.0


def test_wasserstein_metric():
    from src.evaluation.losses import wasserstein_1
    pred = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    w = wasserstein_1(pred, target)
    assert w > 0


def test_gaussian_smooth_centered():
    """Gaussian smoothing of one-hot produces a distribution centered at the target."""
    from src.evaluation.losses import gaussian_smooth

    target = np.zeros(10)
    target[4] = 1.0
    smoothed = gaussian_smooth(target, sigma=1.0)

    # Peak should still be at position 4
    assert np.argmax(smoothed) == 4
    # Adjacent positions should have non-zero weight
    assert smoothed[3] > 0.1
    assert smoothed[5] > 0.1
    # Further positions should have less weight
    assert smoothed[3] > smoothed[1]
    # Should still sum to 1
    assert abs(smoothed.sum() - 1.0) < 1e-10


def test_soft_nll_loss_positive():
    from src.evaluation.losses import soft_nll_loss
    pred = np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.02, 0.02, 0.02, 0.02, 0.02])
    target = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    nll = soft_nll_loss(pred, target)
    assert nll > 0


def test_soft_nll_gaussian_smoothing():
    """Soft NLL uses Gaussian smoothing: adjacent prediction penalized less than distant."""
    from src.evaluation.losses import soft_nll_loss

    # One-hot target at position 4 (score=5)
    target = np.zeros(10)
    target[4] = 1.0

    # Prediction peaked at adjacent position 5 (off by 1)
    pred_adjacent = np.full(10, 0.01)
    pred_adjacent[5] = 0.91
    pred_adjacent /= pred_adjacent.sum()

    # Prediction peaked at distant position 9 (off by 5)
    pred_distant = np.full(10, 0.01)
    pred_distant[9] = 0.91
    pred_distant /= pred_distant.sum()

    loss_adj = soft_nll_loss(pred_adjacent, target)
    loss_far = soft_nll_loss(pred_distant, target)

    # Adjacent prediction should have lower loss thanks to Gaussian smoothing
    assert loss_adj < loss_far, (
        f"Adjacent loss ({loss_adj:.4f}) should be less than distant loss ({loss_far:.4f})"
    )



def test_loss_functions_dict():
    from src.evaluation.losses import LOSS_FUNCTIONS
    assert "rps" in LOSS_FUNCTIONS
    assert "wasserstein_1" in LOSS_FUNCTIONS
    assert "soft_nll" in LOSS_FUNCTIONS

    p = np.array([0.1] * 10)
    q = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for name, fn in LOSS_FUNCTIONS.items():
        result = fn(p, q)
        assert isinstance(result, float), f"LOSS_FUNCTIONS[{name!r}] should return float"


def test_ce_loss_perfect_prediction_is_zero_when_one_hot():
    from src.evaluation.losses import cross_entropy_loss
    p = np.zeros(10)
    p[4] = 1.0
    q = np.zeros(10)
    q[4] = 1.0
    assert cross_entropy_loss(p, q) < 1e-6


def test_ce_loss_uniform_prediction_gives_log_K():
    from src.evaluation.losses import cross_entropy_loss
    p = np.ones(10) / 10
    q = np.zeros(10)
    q[4] = 1.0
    expected = np.log(10)
    assert abs(cross_entropy_loss(p, q) - expected) < 1e-6


def test_ce_loss_greater_than_zero_for_imperfect():
    from src.evaluation.losses import cross_entropy_loss
    p = np.ones(10) / 10
    q = np.zeros(10)
    q[4] = 1.0
    assert cross_entropy_loss(p, q) > 0


def test_ce_loss_blind_to_ordinal_distance():
    """CE only cares about p(true_class), not ordinal distance."""
    from src.evaluation.losses import cross_entropy_loss
    q = np.zeros(10)
    q[4] = 1.0
    # Both predictions have the same p(true_class=4), just differ where the rest goes
    p_near = np.full(10, 0.05)
    p_near[4] = 0.55
    p_far = np.full(10, 0.05)
    p_far[4] = 0.55
    p_far[0] = 0.1  # shift mass far away
    p_far[9] = 0.0
    # Renormalize
    p_near /= p_near.sum()
    p_far_sum = p_far.sum()
    # Actually make them have DIFFERENT off-target distributions but SAME p(4)
    p_near2 = np.full(10, 0.01)
    p_near2[3] = 0.44  # adjacent
    p_near2[4] = 0.5
    p_near2 /= p_near2.sum()
    p_far2 = np.full(10, 0.01)
    p_far2[0] = 0.44  # far away
    p_far2[4] = 0.5
    p_far2 /= p_far2.sum()
    # Both have identical p(4), so CE should be identical
    assert abs(cross_entropy_loss(p_near2, q) - cross_entropy_loss(p_far2, q)) < 1e-6


def test_ce_in_loss_functions_dict():
    from src.evaluation.losses import LOSS_FUNCTIONS
    assert "ce" in LOSS_FUNCTIONS
    p = np.ones(10) / 10
    q = np.zeros(10)
    q[4] = 1.0
    result = LOSS_FUNCTIONS["ce"](p, q)
    assert isinstance(result, float)


import pytest
from src.evaluation.losses import sord_encode_hard, sord_encode_soft, sord_transform_targets, unimodality_penalty, is_unimodal


class TestSordEncodeHard:
    def test_peaked_at_true_class(self):
        target = sord_encode_hard(3, K=5, label_min=1)
        assert target.argmax() == 2

    def test_sums_to_one(self):
        target = sord_encode_hard(3, K=5, label_min=1)
        assert abs(target.sum() - 1.0) < 1e-6

    def test_symmetric_around_true_class(self):
        target = sord_encode_hard(3, K=5, label_min=1)
        assert abs(target[1] - target[3]) < 1e-6

    def test_decays_with_distance(self):
        target = sord_encode_hard(3, K=5, label_min=1)
        assert target[2] > target[1] > target[0]

    def test_length_equals_K(self):
        target = sord_encode_hard(5, K=10, label_min=1)
        assert len(target) == 10


class TestSordEncodeSoft:
    def test_single_rater_equals_hard(self):
        hard = sord_encode_hard(3, K=5, label_min=1)
        annotator_dist = np.array([0, 0, 1, 0, 0], dtype=float)
        soft = sord_encode_soft(annotator_dist, K=5, label_min=1)
        np.testing.assert_allclose(soft, hard, atol=1e-6)

    def test_bimodal_annotators(self):
        annotator_dist = np.array([0, 0.5, 0, 0.5, 0], dtype=float)
        soft = sord_encode_soft(annotator_dist, K=5, label_min=1)
        assert abs(soft.sum() - 1.0) < 1e-6
        assert soft[1] > soft[0]
        assert soft[3] > soft[4]

    def test_sums_to_one(self):
        annotator_dist = np.array([0.2, 0.3, 0.5, 0, 0], dtype=float)
        soft = sord_encode_soft(annotator_dist, K=5, label_min=1)
        assert abs(soft.sum() - 1.0) < 1e-6


class TestUnimodalityPenalty:
    def test_unimodal_logits_low_penalty(self):
        logits = np.array([0.1, 0.5, 1.0, 0.5, 0.1])
        penalty = unimodality_penalty(logits, y=3, label_min=1, t=3.0)
        assert penalty < 2.0

    def test_violated_logits_high_penalty(self):
        logits_good = np.array([0.1, 0.5, 1.0, 0.5, 0.1])
        logits_bad = np.array([1.0, 0.1, 0.5, 0.1, 1.0])
        p_good = unimodality_penalty(logits_good, y=3, label_min=1, t=3.0)
        p_bad = unimodality_penalty(logits_bad, y=3, label_min=1, t=3.0)
        assert p_bad > p_good

    def test_returns_float(self):
        logits = np.array([0.1, 0.5, 1.0, 0.5, 0.1])
        result = unimodality_penalty(logits, y=3, label_min=1, t=3.0)
        assert isinstance(result, float)


class TestIsUnimodal:
    def test_unimodal_distribution(self):
        assert is_unimodal(np.array([0.05, 0.15, 0.50, 0.25, 0.05])) == True

    def test_bimodal_distribution(self):
        assert is_unimodal(np.array([0.30, 0.05, 0.10, 0.50, 0.05])) == False

    def test_uniform_is_unimodal(self):
        assert is_unimodal(np.array([0.2, 0.2, 0.2, 0.2, 0.2])) == True

    def test_monotone_increasing_is_unimodal(self):
        assert is_unimodal(np.array([0.05, 0.10, 0.15, 0.25, 0.45])) == True

    def test_single_element(self):
        assert is_unimodal(np.array([1.0])) == True


class TestSordSigma:
    def test_sigma_1_matches_default(self):
        """sigma=1.0 should produce identical results to no-sigma call."""
        target_default = sord_encode_hard(3, K=5, label_min=1)
        target_sigma1 = sord_encode_hard(3, K=5, label_min=1, sigma=1.0)
        np.testing.assert_allclose(target_sigma1, target_default, atol=1e-10)

    def test_larger_sigma_spreads_mass(self):
        """sigma=2.0 should put more mass on distant classes than sigma=1.0."""
        narrow = sord_encode_hard(3, K=5, label_min=1, sigma=0.5)
        default = sord_encode_hard(3, K=5, label_min=1, sigma=1.0)
        wide = sord_encode_hard(3, K=5, label_min=1, sigma=2.0)
        assert wide[0] > default[0] > narrow[0]
        assert narrow[2] > default[2] > wide[2]

    def test_sigma_preserves_normalization(self):
        for sigma in [0.5, 1.0, 2.0]:
            target = sord_encode_hard(5, K=10, label_min=1, sigma=sigma)
            assert abs(target.sum() - 1.0) < 1e-6

    def test_sigma_preserves_symmetry(self):
        for sigma in [0.5, 1.0, 2.0]:
            target = sord_encode_hard(3, K=5, label_min=1, sigma=sigma)
            assert abs(target[1] - target[3]) < 1e-6

    def test_soft_encode_passes_sigma(self):
        hard = sord_encode_hard(3, K=5, label_min=1, sigma=2.0)
        annotator_dist = np.array([0, 0, 1, 0, 0], dtype=float)
        soft = sord_encode_soft(annotator_dist, K=5, label_min=1, sigma=2.0)
        np.testing.assert_allclose(soft, hard, atol=1e-6)

    def test_transform_passes_sigma(self):
        dists = np.array([[0, 0, 1, 0, 0]], dtype=float)
        default = sord_transform_targets(dists, label_min=1, sigma=1.0)
        wide = sord_transform_targets(dists, label_min=1, sigma=2.0)
        assert not np.allclose(default, wide)

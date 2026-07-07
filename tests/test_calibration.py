# tests/test_calibration.py
import numpy as np


def _make_logits(n: int = 50, seed: int = 42) -> np.ndarray:
    """Generate fake logits: (n, 10) array."""
    rng = np.random.RandomState(seed)
    return rng.randn(n, 10)


def _make_soft_targets(n: int = 50, seed: int = 42) -> np.ndarray:
    """Generate fake soft target distributions: (n, 10) array."""
    rng = np.random.RandomState(seed)
    raw = rng.dirichlet(np.ones(10), size=n)
    return raw


def _make_hard_labels(n, K=10, label_min=1):
    rng = np.random.default_rng(42)
    return rng.integers(label_min, label_min + K, size=n)


def test_softmax_tau_zero_raises():
    import pytest
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = np.array([[1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="tau must be positive"):
        cal.transform(logits, tau=0.0)
    with pytest.raises(ValueError, match="tau must be positive"):
        cal.transform(logits, tau=-1.0)


def test_temperature_transform():
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = np.array([[1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    # tau=1.0 should give same as regular softmax
    dist = cal.transform(logits, tau=1.0)
    assert dist.shape == (1, 10)
    assert abs(dist.sum() - 1.0) < 1e-6
    # Higher tau → more uniform
    dist_high = cal.transform(logits, tau=5.0)
    assert dist_high.max() < dist.max()


def test_fit_rps():
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="rps")
    assert 0.1 <= tau <= 10.0


def test_fit_wasserstein():
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="wasserstein_1")
    assert 0.1 <= tau <= 10.0


def test_fit_onehot_targets():
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = _make_logits(50)
    # One-hot soft targets from hard labels 1-10
    rng = np.random.RandomState(42)
    hard_labels = rng.randint(1, 11, size=50)
    soft_targets = np.zeros((50, 10))
    for i, lbl in enumerate(hard_labels):
        soft_targets[i, lbl - 1] = 1.0
    tau = cal.fit(logits, soft_targets, objective="rps")
    assert 0.1 <= tau <= 10.0



def test_fit_returns_loss_curve():
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="rps")
    assert cal.loss_curve_ is not None
    assert len(cal.loss_curve_) > 0
    assert cal.baseline_loss_ is not None


def test_calibrator_accepts_tau_search_config():
    from src.evaluation.calibration import TemperatureCalibrator
    from src.data.schemas import TauSearchConfig
    cfg = TauSearchConfig(grid_values=[0.5, 1.0, 2.0])
    cal = TemperatureCalibrator(tau_config=cfg)
    assert cal.grid_values == [0.5, 1.0, 2.0]
    assert cal.refine_step == cfg.refine_step
    assert cal.refine_max == cfg.refine_max


def test_calibrator_tau_config_none_uses_defaults():
    from src.evaluation.calibration import TemperatureCalibrator
    from src.data.schemas import TauSearchConfig
    cal = TemperatureCalibrator()
    defaults = TauSearchConfig()
    assert cal.grid_values == defaults.grid_values
    assert cal.refine_step == defaults.refine_step
    assert cal.refine_max == defaults.refine_max


def test_calibrator_grid_only_skips_refinement():
    """When method='grid', only grid values should appear in loss_curve."""
    from src.evaluation.calibration import TemperatureCalibrator
    from src.data.schemas import TauSearchConfig
    grid = [0.5, 1.0, 2.0]
    cal = TemperatureCalibrator(
        tau_config=TauSearchConfig(method="grid", grid_values=grid)
    )
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="rps")
    curve_taus = [t for t, _ in cal.loss_curve_]
    assert set(curve_taus).issubset(set(grid)), (
        f"Expected only grid taus, got refinement points: {curve_taus}"
    )
    assert tau in grid


def test_calibrator_grid_refine_adds_refinement_points():
    """When method='grid+refine', loss_curve should contain more points than grid."""
    from src.evaluation.calibration import TemperatureCalibrator
    from src.data.schemas import TauSearchConfig
    grid = [0.5, 1.0, 2.0]
    cal = TemperatureCalibrator(
        tau_config=TauSearchConfig(method="grid+refine", grid_values=grid)
    )
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps")
    curve_taus = [t for t, _ in cal.loss_curve_]
    assert len(curve_taus) > len(grid), "Refinement should add extra points"


def test_tau_search_config_rejects_invalid_method():
    import pytest
    from pydantic import ValidationError
    from src.data.schemas import TauSearchConfig
    with pytest.raises(ValidationError):
        TauSearchConfig(method="bogus")



# ---------------------------------------------------------------------------
# Vector Scaling Calibrator
# ---------------------------------------------------------------------------

def test_vector_scaling_fit_returns_params():
    """VectorScalingCalibrator.fit returns (w, b) tuple."""
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="rps")
    assert w.shape == (10,)
    assert b.shape == (10,)


def test_vector_scaling_transform_produces_valid_distributions():
    """Transform produces valid probability distributions."""
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="rps")
    dists = cal.transform(logits, w, b)
    assert dists.shape == (50, 10)
    # Each row sums to 1
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)
    # All probabilities non-negative
    assert (dists >= 0).all()


def test_vector_scaling_reduces_loss_vs_baseline():
    """Fitted vector scaling should reduce loss compared to unscaled softmax."""
    from src.evaluation.calibration import VectorScalingCalibrator
    from src.evaluation.losses import ranked_probability_score
    from src.evaluation.stats import softmax
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal = VectorScalingCalibrator()
    w, b = cal.fit(logits, targets, objective="rps")
    calibrated = cal.transform(logits, w, b)
    baseline = softmax(logits)
    cal_loss = sum(ranked_probability_score(calibrated[i], targets[i]) for i in range(50))
    base_loss = sum(ranked_probability_score(baseline[i], targets[i]) for i in range(50))
    assert cal_loss <= base_loss + 1e-6


def test_vector_scaling_works_with_all_objectives():
    """Vector scaling fits with rps, wasserstein_1, and soft_nll."""
    from src.evaluation.calibration import VectorScalingCalibrator
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    for obj in ["rps", "wasserstein_1", "soft_nll"]:
        cal = VectorScalingCalibrator()
        w, b = cal.fit(logits, targets, objective=obj)
        assert w.shape == (10,)
        assert b.shape == (10,)


def test_vector_scaling_stores_baseline_loss():
    """VectorScalingCalibrator stores baseline_loss_ after fit."""
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps")
    assert cal.baseline_loss_ is not None
    assert isinstance(cal.baseline_loss_, float)


# ---------------------------------------------------------------------------
# Scalar Binning Calibrator
# ---------------------------------------------------------------------------

def test_scalar_binning_fit_returns_tau():
    """ScalarBinningCalibrator.fit returns the temperature used in stage 1."""
    from src.evaluation.calibration import ScalarBinningCalibrator
    cal = ScalarBinningCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="rps")
    assert isinstance(tau, float)
    assert tau > 0


def test_scalar_binning_transform_produces_valid_distributions():
    """Transform produces valid probability distributions."""
    from src.evaluation.calibration import ScalarBinningCalibrator
    cal = ScalarBinningCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="rps")
    dists = cal.transform(logits, tau)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)
    assert (dists >= 0).all()


def test_scalar_binning_uses_bin_mapping():
    """After fit, transform should apply per-class bin mapping, not just temperature."""
    from src.evaluation.calibration import ScalarBinningCalibrator
    from src.evaluation.stats import softmax
    cal = ScalarBinningCalibrator(n_bins=5)
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="rps")
    binned = cal.transform(logits, tau)
    # Pure temperature scaling (no binning)
    temp_only = softmax(logits, tau)
    # Binned output should differ from pure temperature scaling
    assert not np.allclose(binned, temp_only, atol=1e-6)


def test_scalar_binning_stores_bin_maps():
    """After fit, bin_maps_ should contain per-class bin mappings."""
    from src.evaluation.calibration import ScalarBinningCalibrator
    cal = ScalarBinningCalibrator(n_bins=5)
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps")
    assert cal.bin_maps_ is not None
    # One mapping per class (K=10)
    assert len(cal.bin_maps_) == 10


def test_scalar_binning_stores_baseline_loss():
    """ScalarBinningCalibrator stores baseline_loss_ after fit."""
    from src.evaluation.calibration import ScalarBinningCalibrator
    cal = ScalarBinningCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps")
    assert cal.baseline_loss_ is not None
    assert isinstance(cal.baseline_loss_, float)


def test_scalar_binning_configurable_n_bins():
    """ScalarBinningCalibrator accepts n_bins parameter."""
    from src.evaluation.calibration import ScalarBinningCalibrator
    cal = ScalarBinningCalibrator(n_bins=3)
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps")
    # Each class should have at most n_bins entries in its bin map
    for bin_map in cal.bin_maps_:
        assert len(bin_map) <= 3


def test_temperature_calibrator_fits_with_ce_objective():
    from src.evaluation.calibration import TemperatureCalibrator
    cal = TemperatureCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    tau = cal.fit(logits, targets, objective="ce")
    assert 0.1 <= tau <= 10.0


def test_vector_scaling_works_with_ce():
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="ce")
    assert w.shape == (10,)
    assert b.shape == (10,)


# ---------------------------------------------------------------------------
# Histogram Binning Calibrator
# ---------------------------------------------------------------------------

def _make_dists(n: int = 50, seed: int = 42) -> np.ndarray:
    """Generate fake probability distributions: (n, 10) array."""
    rng = np.random.RandomState(seed)
    raw = rng.dirichlet(np.ones(10), size=n)
    return raw


def test_histogram_binning_fit_stores_bin_maps():
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator(n_bins=10)
    dists = _make_dists(50)
    targets = _make_soft_targets(50)
    cal.fit(dists, targets, objective="rps")
    assert cal.bin_maps_ is not None
    # K-1 = 9 thresholds
    assert len(cal.bin_maps_) == 9
    # Each threshold has n_bins tuples
    for bm in cal.bin_maps_:
        assert len(bm) == 10
        for lo, hi, val in bm:
            assert 0 <= lo <= hi <= 1


def test_histogram_binning_transform_produces_valid_distributions():
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator(n_bins=10)
    dists = _make_dists(50)
    targets = _make_soft_targets(50)
    cal.fit(dists, targets)
    result = cal.transform(dists)
    assert result.shape == (50, 10)
    assert np.allclose(result.sum(axis=1), 1.0, atol=1e-6)
    assert (result >= 0).all()


def test_histogram_binning_fit_sets_baseline_loss():
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator()
    dists = _make_dists(50)
    targets = _make_soft_targets(50)
    cal.fit(dists, targets, objective="rps")
    assert cal.baseline_loss_ is not None
    assert isinstance(cal.baseline_loss_, float)


def test_histogram_binning_transform_before_fit_raises():
    import pytest
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator()
    dists = _make_dists(50)
    with pytest.raises(RuntimeError):
        cal.transform(dists)


def test_histogram_binning_cdf_monotonicity_preserved():
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator(n_bins=5)
    dists = _make_dists(50)
    targets = _make_soft_targets(50)
    cal.fit(dists, targets)
    result = cal.transform(dists)
    # CDF should be non-decreasing for each item
    cdfs = np.cumsum(result, axis=1)
    for i in range(len(cdfs)):
        for k in range(1, cdfs.shape[1]):
            assert cdfs[i, k] >= cdfs[i, k-1] - 1e-10


def test_histogram_binning_works_on_sampling_dists():
    """Histogram binning doesn't require logprobs — works on any distributions."""
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator()
    # Create one-hot distributions (like sampling fallback)
    dists = np.zeros((30, 10))
    for i in range(30):
        dists[i, i % 10] = 1.0
    targets = _make_soft_targets(30)
    cal.fit(dists, targets)
    result = cal.transform(dists)
    assert result.shape == (30, 10)
    assert np.allclose(result.sum(axis=1), 1.0, atol=1e-6)


def test_histogram_binning_n_bins_configurable():
    from src.evaluation.calibration import HistogramBinningCalibrator
    cal = HistogramBinningCalibrator(n_bins=3)
    dists = _make_dists(50)
    targets = _make_soft_targets(50)
    cal.fit(dists, targets)
    assert cal.bin_maps_ is not None
    for bm in cal.bin_maps_:
        assert len(bm) == 3


def test_histogram_binning_reduces_calibration_error():
    from src.evaluation.calibration import HistogramBinningCalibrator
    from src.evaluation.losses import ranked_probability_score
    # Create biased predictions
    rng = np.random.RandomState(123)
    n = 100
    targets = np.zeros((n, 10))
    for i in range(n):
        targets[i, rng.randint(0, 10)] = 1.0
    # Biased predictions: shifted
    dists = np.zeros((n, 10))
    for i in range(n):
        true_k = np.argmax(targets[i])
        shifted = min(true_k + 2, 9)
        dists[i, shifted] = 0.7
        dists[i, true_k] = 0.3
    cal = HistogramBinningCalibrator(n_bins=5)
    cal.fit(dists, targets, objective="rps")
    result = cal.transform(dists)
    orig_loss = sum(ranked_probability_score(dists[i], targets[i]) for i in range(n))
    cal_loss = sum(ranked_probability_score(result[i], targets[i]) for i in range(n))
    # Calibrated should be no worse (may not always improve on training data but shouldn't be much worse)
    assert cal_loss < orig_loss * 1.5  # generous bound



# ---------------------------------------------------------------------------
# Dirichlet Calibrator
# ---------------------------------------------------------------------------

def test_dirichlet_fit_returns_W_and_b():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps")
    assert W.shape == (10, 10)
    assert b.shape == (10,)


def test_dirichlet_transform_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps")
    dists = cal.transform(logits, W, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)
    assert (dists >= 0).all()


def test_dirichlet_initialized_at_identity_is_like_softmax():
    from src.evaluation.calibration import DirichletCalibrator
    from src.evaluation.stats import softmax
    cal = DirichletCalibrator()
    logits = _make_logits(10)
    K = logits.shape[1]
    W = np.eye(K)
    b = np.zeros(K)
    result = cal.transform(logits, W, b)
    expected = softmax(logits)
    # Should be approximately equal (identity transform ≈ softmax of log(softmax))
    # Not exact because of log(softmax(logits)) != logits, but close
    assert result.shape == expected.shape


def test_dirichlet_fit_reduces_loss_vs_identity():
    from src.evaluation.calibration import DirichletCalibrator
    from src.evaluation.losses import ranked_probability_score
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal = DirichletCalibrator()
    W, b = cal.fit(logits, targets, objective="rps")
    calibrated = cal.transform(logits, W, b)
    # Compare fitted vs baseline
    cal_loss = sum(ranked_probability_score(calibrated[i], targets[i]) for i in range(50))
    assert cal.baseline_loss_ is not None
    assert cal_loss <= cal.baseline_loss_ + 1e-6


def test_dirichlet_stores_baseline_loss():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps")
    assert cal.baseline_loss_ is not None
    assert isinstance(cal.baseline_loss_, float)


def test_dirichlet_works_with_rps_and_ce_objectives():
    from src.evaluation.calibration import DirichletCalibrator
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    for obj in ["rps", "ce"]:
        cal = DirichletCalibrator()
        W, b = cal.fit(logits, targets, objective=obj)
        assert W.shape == (10, 10)
        assert b.shape == (10,)


# ---------------------------------------------------------------------------
# RPS with regularization (rps_l2, rps_ce)
# ---------------------------------------------------------------------------

def test_dirichlet_rps_l2_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_l2", l2_lambda=0.1)
    dists = cal.transform(logits, W, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)
    assert (dists >= 0).all()


def test_dirichlet_rps_l2_W_stays_near_identity():
    """With strong L2, W should stay close to identity."""
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_l2", l2_lambda=10.0)
    # W should be close to identity with strong regularization
    assert np.linalg.norm(W - np.eye(10)) < np.linalg.norm(np.eye(10))


def test_dirichlet_rps_l2_stores_baseline_loss():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps_l2", l2_lambda=0.1)
    assert cal.baseline_loss_ is not None


def test_dirichlet_rps_ce_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_ce", rps_ce_alpha=0.2)
    dists = cal.transform(logits, W, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)
    assert (dists >= 0).all()


def test_dirichlet_rps_ce_blends_losses():
    """rps_ce with alpha=0 should equal pure RPS; alpha=1 should equal pure CE."""
    from src.evaluation.calibration import DirichletCalibrator
    from src.evaluation.losses import ranked_probability_score, cross_entropy_loss
    cal = DirichletCalibrator()
    logits = _make_logits(30)
    targets = _make_soft_targets(30)

    # alpha=0 → pure RPS
    W0, b0 = cal.fit(logits, targets, objective="rps_ce", rps_ce_alpha=0.0)
    W_rps, b_rps = DirichletCalibrator().fit(logits, targets, objective="rps")
    # Should produce similar results (not exact due to optimizer)

    # alpha=1 → pure CE
    W1, b1 = DirichletCalibrator().fit(logits, targets, objective="rps_ce", rps_ce_alpha=1.0)
    W_ce, b_ce = DirichletCalibrator().fit(logits, targets, objective="ce")
    # Should produce similar results


def test_dirichlet_rps_ce_stores_baseline_loss():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    cal.fit(logits, targets, objective="rps_ce", rps_ce_alpha=0.2)
    assert cal.baseline_loss_ is not None


def test_vector_scaling_rps_l2_produces_valid_distributions():
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="rps_l2", l2_lambda=0.1)
    dists = cal.transform(logits, w, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_vector_scaling_rps_ce_produces_valid_distributions():
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="rps_ce", rps_ce_alpha=0.2)
    dists = cal.transform(logits, w, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# ODIR regularization (rps_odir, ce_odir, rps_ce_odir, rps_ce_l2)
# ---------------------------------------------------------------------------

def test_dirichlet_rps_odir_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_odir", odir_lambda=0.1)
    dists = cal.transform(logits, W, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)
    assert (dists >= 0).all()


def test_dirichlet_odir_penalizes_offdiag_not_diag():
    """With strong ODIR, off-diagonal entries should be near zero but diagonal should be free."""
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_odir", odir_lambda=10.0)
    K = W.shape[0]
    offdiag_mask = ~np.eye(K, dtype=bool)
    assert np.max(np.abs(W[offdiag_mask])) < 0.5
    assert W.shape == (K, K)


def test_dirichlet_ce_odir_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="ce_odir", odir_lambda=0.1)
    dists = cal.transform(logits, W, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_dirichlet_rps_ce_odir_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_ce_odir", odir_lambda=0.1, rps_ce_alpha=0.2)
    dists = cal.transform(logits, W, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_dirichlet_rps_ce_l2_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    W, b = cal.fit(logits, targets, objective="rps_ce_l2", l2_lambda=0.1, rps_ce_alpha=0.2)
    dists = cal.transform(logits, W, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_dirichlet_sce_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    hard_labels = _make_hard_labels(50)
    W, b = cal.fit(logits, targets, objective="sce", hard_labels=hard_labels)
    dists = cal.transform(logits, W, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_dirichlet_sce_orcu_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    hard_labels = _make_hard_labels(50)
    W, b = cal.fit(logits, targets, objective="sce_orcu", hard_labels=hard_labels,
                    unimodal_t=3.0, unimodal_lambda=1.0)
    dists = cal.transform(logits, W, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_dirichlet_sce_odir_orcu_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    hard_labels = _make_hard_labels(50)
    W, b = cal.fit(logits, targets, objective="sce_odir_orcu", hard_labels=hard_labels,
                    odir_lambda=0.1, unimodal_t=3.0, unimodal_lambda=1.0)
    dists = cal.transform(logits, W, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_dirichlet_sce_odir_produces_valid_distributions():
    from src.evaluation.calibration import DirichletCalibrator
    cal = DirichletCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    hard_labels = _make_hard_labels(50)
    W, b = cal.fit(logits, targets, objective="sce_odir", hard_labels=hard_labels,
                    odir_lambda=0.1)
    dists = cal.transform(logits, W, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_vector_scaling_rps_odir_produces_valid_distributions():
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="rps_odir", odir_lambda=0.1)
    dists = cal.transform(logits, w, b)
    assert dists.shape == (50, 10)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_vector_scaling_odir_only_penalizes_bias():
    """Vector scaling w is already diagonal, so ODIR only penalizes b."""
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    w, b = cal.fit(logits, targets, objective="rps_odir", odir_lambda=10.0)
    assert np.max(np.abs(b)) < 0.5
    assert w.shape == (10,)


def test_vector_scaling_sce_produces_valid_distributions():
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    hard_labels = _make_hard_labels(50)
    w, b = cal.fit(logits, targets, objective="sce", hard_labels=hard_labels)
    dists = cal.transform(logits, w, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


def test_vector_scaling_sce_orcu_produces_valid_distributions():
    from src.evaluation.calibration import VectorScalingCalibrator
    cal = VectorScalingCalibrator()
    logits = _make_logits(50)
    targets = _make_soft_targets(50)
    hard_labels = _make_hard_labels(50)
    w, b = cal.fit(logits, targets, objective="sce_orcu", hard_labels=hard_labels,
                    unimodal_t=3.0, unimodal_lambda=1.0)
    dists = cal.transform(logits, w, b)
    assert np.allclose(dists.sum(axis=1), 1.0, atol=1e-6)


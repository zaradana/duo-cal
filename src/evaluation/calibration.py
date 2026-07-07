# src/calibration.py
from __future__ import annotations

from functools import partial

import numpy as np
from scipy.optimize import minimize

from src.evaluation.stats import softmax
from src.evaluation.losses import LOSS_FUNCTIONS
from src.core.logger import get_logger
from src.data.schemas import TauSearchConfig

logger = get_logger(__name__)

# Composite objectives (rps_l2, rps_ce) use RPS as the base loss.
# Map them so simple calibrators (temperature, scalar_binning) can look up a loss function.
_BASE_OBJECTIVE = {"rps_l2": "rps", "rps_ce": "rps", "ce_l2": "ce", "ce_l1": "ce",
                   "rps_odir": "rps", "ce_odir": "ce", "rps_ce_odir": "rps", "rps_ce_l2": "rps",
                   "w1_ce": "wasserstein_1", "w1_ce_odir": "wasserstein_1", "w1_ce_l2": "wasserstein_1",
                   "w1_odir": "wasserstein_1",
                   "sce": "ce", "sce_odir": "ce", "sce_orcu": "ce", "sce_odir_orcu": "ce",
                   "ce_orcu": "ce"}


def _resolve_loss_fn(objective: str, soft_nll_sigma: float = 1.0):
    """Resolve an objective name to a per-item loss function.

    Handles composite objectives (rps_l2, rps_ce) by mapping to their base loss.
    """
    base = _BASE_OBJECTIVE.get(objective, objective)
    loss_fn = LOSS_FUNCTIONS[base]
    if base == "soft_nll":
        loss_fn = partial(loss_fn, sigma=soft_nll_sigma)
    return loss_fn


class TemperatureCalibrator:
    def __init__(
        self,
        tau_config: TauSearchConfig | None = None,
    ):
        cfg = tau_config or TauSearchConfig()
        self.grid_values = cfg.grid_values
        self.refine_step = cfg.refine_step
        self.refine_max = cfg.refine_max
        self._method = cfg.method
        self.loss_curve_: list[tuple[float, float]] | None = None
        self.baseline_loss_: float | None = None

    def fit(
        self,
        logits: np.ndarray,
        target_dists: np.ndarray,
        objective: str = "rps",
        soft_nll_sigma: float = 1.0,
    ) -> float:
        """Fit temperature on validation data.

        Args:
            logits: (n, K) array of logits.
            target_dists: (n, K) array of target distributions (soft).
            objective: loss function name — one of 'rps', 'wasserstein_1', 'soft_nll'.
            soft_nll_sigma: Gaussian smoothing bandwidth for soft_nll objective.
        """
        target_dists = np.asarray(target_dists)

        loss_fn = _resolve_loss_fn(objective, soft_nll_sigma)

        def total_loss(tau: float) -> float:
            preds = softmax(logits, tau)
            return sum(loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))

        # Grid search
        self.loss_curve_ = []
        for tau in self.grid_values:
            loss = total_loss(tau)
            self.loss_curve_.append((tau, loss))

        sorted_grid = sorted(set(self.grid_values))
        best_tau, best_loss = min(self.loss_curve_, key=lambda x: x[1])

        # Local refinement: span from previous grid value to next grid value
        if self._method == "grid+refine":
            best_idx = sorted_grid.index(best_tau)
            inc = self.refine_step
            lo = (sorted_grid[best_idx - 1] + inc) if best_idx > 0 else inc
            if best_idx < len(sorted_grid) - 1:
                hi = sorted_grid[best_idx + 1] - inc
            elif len(sorted_grid) >= 2:
                hi = min(best_tau + (sorted_grid[-1] - sorted_grid[-2]), self.refine_max)
            else:
                hi = self.refine_max
            tau = lo
            while tau <= hi + 1e-9:
                loss = total_loss(tau)
                self.loss_curve_.append((tau, loss))
                if loss < best_loss:
                    best_loss = loss
                    best_tau = tau
                tau += inc

        self.baseline_loss_ = total_loss(1.0)
        return float(best_tau)

    def transform(self, logits: np.ndarray, tau: float) -> np.ndarray:
        """Apply temperature and return calibrated distribution."""
        return softmax(logits, tau)


class VectorScalingCalibrator:
    """Vector scaling: learns per-class weights w and biases b.

    Calibrated distribution: softmax(w * logits + b)
    """

    def __init__(self) -> None:
        self.baseline_loss_: float | None = None

    def fit(
        self,
        logits: np.ndarray,
        target_dists: np.ndarray,
        objective: str = "rps",
        soft_nll_sigma: float = 1.0,
        l2_lambda: float = 0.1,
        rps_ce_alpha: float = 0.2,
        l1_lambda: float = 0.1,
        odir_lambda: float = 0.1,
        hard_labels: np.ndarray | None = None,
        unimodal_t: float = 3.0,
        unimodal_lambda: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit w and b on validation data. Returns (w, b)."""
        target_dists = np.asarray(target_dists)
        K = logits.shape[1]

        # Determine the base loss function
        base = _BASE_OBJECTIVE.get(objective)
        if base is not None:
            base_loss_fn = LOSS_FUNCTIONS[base]
        elif objective in ("ce_l2", "ce_l1", "ce_odir"):
            base_loss_fn = LOSS_FUNCTIONS["ce"]
        else:
            base_loss_fn = LOSS_FUNCTIONS[objective]
            if objective == "soft_nll":
                base_loss_fn = partial(base_loss_fn, sigma=soft_nll_sigma)

        # For blend objectives, also need the CE loss
        _blend_objectives = ("rps_ce", "rps_ce_l2", "rps_ce_odir", "w1_ce", "w1_ce_l2", "w1_ce_odir")
        if objective in _blend_objectives:
            ce_loss_fn = LOSS_FUNCTIONS["ce"]

        # ORCU objectives: import unimodality penalty
        _orcu_objectives = ("sce_orcu", "sce_odir_orcu", "ce_orcu")
        if objective in _orcu_objectives:
            from src.evaluation.losses import unimodality_penalty as _uni_penalty

        def total_loss(params: np.ndarray) -> float:
            w = params[:K]
            b = params[K:]
            scaled = logits * w + b
            preds = softmax(scaled)

            base = sum(base_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))

            if objective in ("rps_l2", "ce_l2"):
                reg = l2_lambda * (np.sum((w - 1)**2) + np.sum(b**2))
                return base + reg
            elif objective == "ce_l1":
                reg = l1_lambda * (np.sum(np.abs(w - 1)) + np.sum(np.abs(b)))
                return base + reg
            elif objective in ("rps_odir", "ce_odir", "w1_odir"):
                reg = odir_lambda * np.sum(b**2)
                return base + reg
            elif objective in ("rps_ce", "w1_ce"):
                ce = sum(ce_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))
                return (1 - rps_ce_alpha) * base + rps_ce_alpha * ce
            elif objective in ("rps_ce_l2", "w1_ce_l2"):
                ce = sum(ce_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))
                blend = (1 - rps_ce_alpha) * base + rps_ce_alpha * ce
                reg = l2_lambda * (np.sum((w - 1)**2) + np.sum(b**2))
                return blend + reg
            elif objective in ("rps_ce_odir", "w1_ce_odir"):
                ce = sum(ce_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))
                blend = (1 - rps_ce_alpha) * base + rps_ce_alpha * ce
                reg = odir_lambda * np.sum(b**2)
                return blend + reg
            elif objective == "sce":
                return base
            elif objective == "sce_odir":
                reg = odir_lambda * np.sum(b**2)
                return base + reg
            elif objective in ("sce_orcu", "ce_orcu"):
                uni = unimodal_lambda * sum(
                    _uni_penalty(scaled[i], int(hard_labels[i]), label_min=1, t=unimodal_t)
                    for i in range(len(logits))
                )
                return base + uni
            elif objective == "sce_odir_orcu":
                odir_reg = odir_lambda * np.sum(b**2)
                uni = unimodal_lambda * sum(
                    _uni_penalty(scaled[i], int(hard_labels[i]), label_min=1, t=unimodal_t)
                    for i in range(len(logits))
                )
                return base + odir_reg + uni
            else:
                return base

        # Baseline: w=1, b=0 (standard softmax)
        self.baseline_loss_ = total_loss(np.concatenate([np.ones(K), np.zeros(K)]))

        # Initialize at identity scaling
        x0 = np.concatenate([np.ones(K), np.zeros(K)])
        result = minimize(total_loss, x0, method="L-BFGS-B")

        w = result.x[:K]
        b = result.x[K:]
        return w, b

    def transform(self, logits: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Apply vector scaling and return calibrated distributions."""
        scaled = logits * w + b
        return softmax(scaled)


class ScalarBinningCalibrator:
    """Scaling-binning: temperature scaling + per-class histogram binning.

    Stage 1: Fit temperature scaling on val set using the objective.
    Stage 2: Per-class, bin calibrated P(k) into B bins and replace
             with empirical frequency from val set.
    """

    def __init__(
        self,
        tau_config: TauSearchConfig | None = None,
        n_bins: int = 10,
    ) -> None:
        self._temp_cal = TemperatureCalibrator(tau_config=tau_config)
        self.n_bins = n_bins
        self.bin_maps_: list[list[tuple[float, float, float]]] | None = None
        self.baseline_loss_: float | None = None

    def fit(
        self,
        logits: np.ndarray,
        target_dists: np.ndarray,
        objective: str = "rps",
        soft_nll_sigma: float = 1.0,
    ) -> float:
        """Fit temperature + bin mapping on validation data. Returns tau."""
        target_dists = np.asarray(target_dists)

        # Stage 1: temperature scaling
        tau = self._temp_cal.fit(logits, target_dists, objective=objective,
                                 soft_nll_sigma=soft_nll_sigma)
        self.baseline_loss_ = self._temp_cal.baseline_loss_

        # Stage 2: build per-class bin mappings from val set
        scaled_probs = softmax(logits, tau)
        K = logits.shape[1]

        # For each class k, compute empirical frequency of class k per bin
        # target_dists is soft — use argmax for hard labels
        hard_targets = np.argmax(target_dists, axis=1)

        self.bin_maps_ = []
        for k in range(K):
            probs_k = scaled_probs[:, k]
            bin_map: list[tuple[float, float, float]] = []
            for b in range(self.n_bins):
                lo = b / self.n_bins
                hi = (b + 1) / self.n_bins
                mask = (probs_k >= lo) & (probs_k < hi if b < self.n_bins - 1 else probs_k <= hi)
                if mask.any():
                    empirical_freq = (hard_targets[mask] == k).mean()
                    bin_map.append((lo, hi, float(empirical_freq)))
                else:
                    bin_map.append((lo, hi, (lo + hi) / 2))
            self.bin_maps_.append(bin_map)

        return tau

    def transform(self, logits: np.ndarray, tau: float) -> np.ndarray:
        """Apply temperature scaling + bin mapping."""
        scaled_probs = softmax(logits, tau)

        if self.bin_maps_ is None:
            return scaled_probs

        n, K = scaled_probs.shape
        binned = np.zeros_like(scaled_probs)

        for k in range(K):
            for i in range(n):
                p = scaled_probs[i, k]
                # Find which bin this probability falls into
                for lo, hi, emp_freq in self.bin_maps_[k]:
                    if lo <= p < hi or (p == hi and hi == 1.0):
                        binned[i, k] = emp_freq
                        break
                else:
                    binned[i, k] = p  # fallback

        # Renormalize rows to sum to 1
        row_sums = binned.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        binned = binned / row_sums

        return binned


class HistogramBinningCalibrator:
    """Ordinal-adapted histogram binning in cumulative probability space.

    For each CDF threshold k (0..K-2):
    1. Bin predicted CDF values into B equal-width bins over [0, 1]
    2. Replace with average true CDF value per bin
    3. Enforce CDF monotonicity post-hoc
    4. Recover probability distribution from recalibrated CDF

    Does NOT require logits — operates on distributions directly.
    """

    def __init__(self, n_bins: int = 10) -> None:
        self.n_bins = n_bins
        self.bin_maps_: list[list[tuple[float, float, float]]] | None = None
        self.baseline_loss_: float | None = None

    def fit(
        self,
        dists: np.ndarray,
        target_dists: np.ndarray,
        objective: str = "rps",
        soft_nll_sigma: float = 1.0,
    ) -> None:
        dists = np.asarray(dists)
        target_dists = np.asarray(target_dists)
        K = dists.shape[1]

        # Compute baseline loss
        loss_fn = _resolve_loss_fn(objective, soft_nll_sigma)
        self.baseline_loss_ = float(sum(
            loss_fn(dists[i], target_dists[i]) for i in range(len(dists))
        ))

        # Convert to CDFs (K-1 thresholds, drop last which is always 1)
        pred_cdfs = np.cumsum(dists, axis=1)[:, :-1]
        true_cdfs = np.cumsum(target_dists, axis=1)[:, :-1]

        self.bin_maps_ = []
        for k in range(K - 1):
            bin_map: list[tuple[float, float, float]] = []
            for b in range(self.n_bins):
                lo = b / self.n_bins
                hi = (b + 1) / self.n_bins
                if b < self.n_bins - 1:
                    mask = (pred_cdfs[:, k] >= lo) & (pred_cdfs[:, k] < hi)
                else:
                    mask = (pred_cdfs[:, k] >= lo) & (pred_cdfs[:, k] <= hi)
                if mask.any():
                    avg_true = float(np.mean(true_cdfs[mask, k]))
                else:
                    avg_true = (lo + hi) / 2
                bin_map.append((lo, hi, avg_true))
            self.bin_maps_.append(bin_map)

    def transform(self, dists: np.ndarray) -> np.ndarray:
        if self.bin_maps_ is None:
            raise RuntimeError("Must call fit() before transform()")

        dists = np.asarray(dists)
        n, K = dists.shape
        pred_cdfs = np.clip(np.cumsum(dists, axis=1)[:, :-1], 0.0, 1.0)

        recal_cdfs = np.zeros((n, K - 1))
        edges = np.linspace(0, 1, self.n_bins + 1)
        for k, bin_map in enumerate(self.bin_maps_):
            avg_trues = np.array([entry[2] for entry in bin_map])
            bin_indices = np.clip(np.digitize(pred_cdfs[:, k], edges[1:]), 0, self.n_bins - 1)
            recal_cdfs[:, k] = avg_trues[bin_indices]

        # Enforce cross-threshold monotonicity: F_k >= F_{k-1}
        for k in range(1, K - 1):
            recal_cdfs[:, k] = np.maximum(recal_cdfs[:, k], recal_cdfs[:, k - 1])

        # Recover probabilities from CDF
        probs = np.zeros((n, K))
        probs[:, 0] = recal_cdfs[:, 0]
        for k in range(1, K - 1):
            probs[:, k] = recal_cdfs[:, k] - recal_cdfs[:, k - 1]
        probs[:, K - 1] = 1.0 - recal_cdfs[:, K - 2]

        # Clamp and renormalize
        probs = np.maximum(probs, 0.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        probs = probs / row_sums

        return probs


class IsotonicRegressionCalibrator:
    """Isotonic regression calibration in cumulative probability space.

    Applies sklearn IsotonicRegression independently for each CDF threshold.
    Post-hoc cross-threshold monotonicity enforcement.

    Does NOT require logits — operates on distributions directly.
    """

    def __init__(self) -> None:
        self._regressors: list | None = None
        self.baseline_loss_: float | None = None

    def fit(
        self,
        dists: np.ndarray,
        target_dists: np.ndarray,
        objective: str = "rps",
        soft_nll_sigma: float = 1.0,
    ) -> None:
        from sklearn.isotonic import IsotonicRegression

        dists = np.asarray(dists)
        target_dists = np.asarray(target_dists)
        K = dists.shape[1]

        loss_fn = _resolve_loss_fn(objective, soft_nll_sigma)
        self.baseline_loss_ = float(sum(
            loss_fn(dists[i], target_dists[i]) for i in range(len(dists))
        ))

        pred_cdfs = np.cumsum(dists, axis=1)[:, :-1]
        true_cdfs = np.cumsum(target_dists, axis=1)[:, :-1]

        self._regressors = []
        for k in range(K - 1):
            ir = IsotonicRegression(out_of_bounds="clip", increasing=True)
            ir.fit(pred_cdfs[:, k], true_cdfs[:, k])
            self._regressors.append(ir)

    def transform(self, dists: np.ndarray) -> np.ndarray:
        if self._regressors is None:
            raise RuntimeError("Must call fit() before transform()")

        dists = np.asarray(dists)
        n, K = dists.shape
        pred_cdfs = np.cumsum(dists, axis=1)[:, :-1]

        recal_cdfs = np.zeros((n, K - 1))
        for k, ir in enumerate(self._regressors):
            recal_cdfs[:, k] = ir.predict(pred_cdfs[:, k])

        # Enforce cross-threshold monotonicity
        for k in range(1, K - 1):
            recal_cdfs[:, k] = np.maximum(recal_cdfs[:, k], recal_cdfs[:, k - 1])

        # Recover probabilities from CDF
        probs = np.zeros((n, K))
        probs[:, 0] = recal_cdfs[:, 0]
        for k in range(1, K - 1):
            probs[:, k] = recal_cdfs[:, k] - recal_cdfs[:, k - 1]
        probs[:, K - 1] = 1.0 - recal_cdfs[:, K - 2]

        probs = np.maximum(probs, 0.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        probs = probs / row_sums

        return probs


class DirichletCalibrator:
    """Dirichlet calibration: calibrated = softmax(W @ log(P̂) + b).

    W is K×K, b is K-vector. Fit via L-BFGS-B.
    Subsumes temperature scaling (W=τI) and vector scaling (W=diag(v)).
    """

    def __init__(self) -> None:
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None
        self.baseline_loss_: float | None = None

    def fit(
        self,
        logits: np.ndarray,
        target_dists: np.ndarray,
        objective: str = "rps",
        soft_nll_sigma: float = 1.0,
        l2_lambda: float = 0.1,
        rps_ce_alpha: float = 0.2,
        l1_lambda: float = 0.1,
        odir_lambda: float = 0.1,
        hard_labels: np.ndarray | None = None,
        unimodal_t: float = 3.0,
        unimodal_lambda: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        logits = np.asarray(logits)
        target_dists = np.asarray(target_dists)
        K = logits.shape[1]
        eps = 1e-10

        if len(logits) < K * K:
            logger.warning(
                f"DirichletCalibrator: val set has {len(logits)} items but K²={K*K} — "
                f"may overfit ({K*K + K} parameters). Identity initialization provides fallback."
            )

        # Determine the base loss function
        base = _BASE_OBJECTIVE.get(objective)
        if base is not None:
            base_loss_fn = LOSS_FUNCTIONS[base]
        else:
            base_loss_fn = LOSS_FUNCTIONS[objective]
            if objective == "soft_nll":
                base_loss_fn = partial(base_loss_fn, sigma=soft_nll_sigma)

        # For blend objectives, also need the CE loss
        _blend_objectives = ("rps_ce", "rps_ce_l2", "rps_ce_odir", "w1_ce", "w1_ce_l2", "w1_ce_odir")
        if objective in _blend_objectives:
            ce_loss_fn = LOSS_FUNCTIONS["ce"]

        # ORCU objectives: import unimodality penalty
        _orcu_objectives = ("sce_orcu", "sce_odir_orcu", "ce_orcu")
        if objective in _orcu_objectives:
            from src.evaluation.losses import unimodality_penalty as _uni_penalty

        # Convert logits to log-probabilities
        probs = softmax(logits)
        log_probs = np.log(probs + eps)

        def total_loss(params: np.ndarray) -> float:
            W = params[:K*K].reshape(K, K)
            b = params[K*K:]
            transformed = log_probs @ W.T + b
            preds = softmax(transformed)

            loss_base = sum(base_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))

            if objective in ("rps_l2", "ce_l2"):
                reg = l2_lambda * (np.sum((W - np.eye(K))**2) + np.sum(b**2))
                return loss_base + reg
            elif objective == "ce_l1":
                reg = l1_lambda * (np.sum(np.abs(W - np.eye(K))) + np.sum(np.abs(b)))
                return loss_base + reg
            elif objective in ("rps_odir", "ce_odir", "w1_odir"):
                offdiag_mask = ~np.eye(K, dtype=bool)
                reg = odir_lambda * (np.sum(W[offdiag_mask]**2) + np.sum(b**2))
                return loss_base + reg
            elif objective in ("rps_ce", "w1_ce"):
                ce = sum(ce_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))
                return (1 - rps_ce_alpha) * loss_base + rps_ce_alpha * ce
            elif objective in ("rps_ce_l2", "w1_ce_l2"):
                ce = sum(ce_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))
                blend = (1 - rps_ce_alpha) * loss_base + rps_ce_alpha * ce
                reg = l2_lambda * (np.sum((W - np.eye(K))**2) + np.sum(b**2))
                return blend + reg
            elif objective in ("rps_ce_odir", "w1_ce_odir"):
                ce = sum(ce_loss_fn(preds[i], target_dists[i]) for i in range(len(logits)))
                blend = (1 - rps_ce_alpha) * loss_base + rps_ce_alpha * ce
                offdiag_mask = ~np.eye(K, dtype=bool)
                reg = odir_lambda * (np.sum(W[offdiag_mask]**2) + np.sum(b**2))
                return blend + reg
            elif objective == "sce":
                return loss_base
            elif objective == "sce_odir":
                offdiag_mask = ~np.eye(K, dtype=bool)
                reg = odir_lambda * (np.sum(W[offdiag_mask]**2) + np.sum(b**2))
                return loss_base + reg
            elif objective in ("sce_orcu", "ce_orcu"):
                uni = unimodal_lambda * sum(
                    _uni_penalty(transformed[i], int(hard_labels[i]), label_min=1, t=unimodal_t)
                    for i in range(len(logits))
                )
                return loss_base + uni
            elif objective == "sce_odir_orcu":
                offdiag_mask = ~np.eye(K, dtype=bool)
                odir_reg = odir_lambda * (np.sum(W[offdiag_mask]**2) + np.sum(b**2))
                uni = unimodal_lambda * sum(
                    _uni_penalty(transformed[i], int(hard_labels[i]), label_min=1, t=unimodal_t)
                    for i in range(len(logits))
                )
                return loss_base + odir_reg + uni
            else:
                return loss_base

        # Baseline: W=I, b=0
        x0 = np.concatenate([np.eye(K).ravel(), np.zeros(K)])
        self.baseline_loss_ = total_loss(x0)

        result = minimize(total_loss, x0, method="L-BFGS-B")

        self.W_ = result.x[:K*K].reshape(K, K)
        self.b_ = result.x[K*K:]
        return self.W_, self.b_

    def transform(
        self,
        logits: np.ndarray,
        W: np.ndarray,
        b: np.ndarray,
    ) -> np.ndarray:
        logits = np.asarray(logits)
        eps = 1e-10
        probs = softmax(logits)
        log_probs = np.log(probs + eps)
        transformed = log_probs @ W.T + b
        return softmax(transformed)

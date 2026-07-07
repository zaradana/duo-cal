"""Tests for figure generation modules."""
from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for CI

from pathlib import Path
import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure


class TestStyles:
    def test_apply_neurips_style_sets_rcparams(self):
        from src.figures.styles import apply_neurips_style
        apply_neurips_style()
        import matplotlib.pyplot as plt
        assert plt.rcParams["figure.figsize"][0] == pytest.approx(5.5, abs=0.1)
        assert plt.rcParams["font.size"] == 10

    def test_get_color_palette_returns_enough_colors(self):
        from src.figures.styles import get_color_palette
        colors = get_color_palette(8)
        assert len(colors) == 8
        assert all(isinstance(c, (str, tuple)) for c in colors)

    def test_save_figure_creates_pdf_and_png(self, tmp_path):
        from src.figures.styles import save_figure
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        save_figure(fig, tmp_path / "test_fig")
        assert (tmp_path / "test_fig.pdf").exists()
        assert (tmp_path / "test_fig.png").exists()
        plt.close(fig)


class TestDatasetStats:
    @pytest.fixture
    def sample_data_dir(self, tmp_path):
        """Create minimal dataset structure for testing."""
        for emotion in ["sadness", "optimism"]:
            d = tmp_path / emotion
            d.mkdir()
            ref = d / "reference.csv"
            ref.write_text(
                "item_id,sentence,score\n"
                + "".join(f"item_{i:03d},text {i},{(i % 10) + 1}\n" for i in range(20))
            )
            expert = d / "expert1.csv"
            expert.write_text(
                "sentences,score\n"
                + "".join(f"text {i},{(i % 10) + 1}\n" for i in range(20))
            )
        return tmp_path

    def test_plot_dataset_stats_returns_figure(self, sample_data_dir):
        from src.figures.dataset_stats import plot_dataset_stats
        fig = plot_dataset_stats(
            data_dir=sample_data_dir,
            emotions=["sadness", "optimism"],
        )
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2
        plt.close(fig)

    def test_plot_dataset_stats_bar_has_correct_count(self, sample_data_dir):
        from src.figures.dataset_stats import load_dataset_counts
        counts = load_dataset_counts(sample_data_dir, ["sadness", "optimism"])
        assert counts == {"sadness": 20, "optimism": 20}


class TestReliabilityDiagram:
    @pytest.fixture
    def binned_data(self):
        """Synthetic binned reliability data for two models."""
        centers = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        return {
            "model_a": {
                "bin_centers": centers,
                "empirical_freq": [0.04, 0.12, 0.28, 0.33, 0.42, 0.58, 0.62, 0.71, 0.88, 0.93],
                "counts": [100, 80, 60, 50, 40, 40, 50, 60, 80, 100],
            },
            "model_b": {
                "bin_centers": centers,
                "empirical_freq": [0.10, 0.20, 0.22, 0.40, 0.50, 0.55, 0.70, 0.78, 0.80, 0.90],
                "counts": [90, 70, 50, 40, 35, 35, 40, 50, 70, 90],
            },
        }

    def test_plot_reliability_returns_figure(self, binned_data):
        from src.figures.reliability import plot_reliability_diagram
        fig = plot_reliability_diagram(binned_data)
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_reliability_one_subplot_per_model(self, binned_data):
        from src.figures.reliability import plot_reliability_diagram
        fig = plot_reliability_diagram(binned_data)
        # 2 models → 2 visible subplots, each with a diagonal line and bars
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(visible) == 2
        for ax in visible:
            assert len(ax.lines) >= 1  # diagonal
            assert len(ax.patches) >= 1  # bars
        plt.close(fig)

    def test_plot_reliability_with_calibration_scores(self, binned_data):
        from src.figures.reliability import plot_reliability_diagram
        cal_scores = {
            "model_a": {"ece": 0.03, "ace": 0.02, "sce": 0.04},
            "model_b": {"ece": 0.06, "ace": 0.05, "sce": 0.07},
        }
        uncal_scores = {
            "model_a": {"ece": 0.05, "ace": 0.04, "sce": 0.06},
            "model_b": {"ece": 0.08, "ace": 0.07, "sce": 0.09},
        }
        fig = plot_reliability_diagram(
            binned_data, calibration_scores=cal_scores,
            uncalibrated_scores=uncal_scores,
        )
        # Annotations were removed; just verify the figure renders without error
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(visible) == 2
        plt.close(fig)

    def test_plot_reliability_with_uncalibrated_overlay(self, binned_data):
        from src.figures.reliability import plot_reliability_diagram
        centers = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        uncal = {
            "model_a": {
                "bin_centers": centers,
                "empirical_freq": [0.08, 0.18, 0.30, 0.38, 0.48, 0.52, 0.60, 0.68, 0.82, 0.88],
                "counts": [100, 80, 60, 50, 40, 40, 50, 60, 80, 100],
            },
            "model_b": {
                "bin_centers": centers,
                "empirical_freq": [0.15, 0.25, 0.28, 0.45, 0.55, 0.52, 0.65, 0.72, 0.75, 0.85],
                "counts": [90, 70, 50, 40, 35, 35, 40, 50, 70, 90],
            },
        }
        fig = plot_reliability_diagram(binned_data, uncalibrated_data=uncal)
        visible = [ax for ax in fig.axes if ax.get_visible()]
        for ax in visible:
            # Should have both calibrated (solid) and uncalibrated (hatched) bars
            assert len(ax.patches) >= 2
        plt.close(fig)

    def test_plot_reliability_from_predictions(self, tmp_path):
        """Integration: predictions.jsonl → binning → diagram."""
        from src.figures.reliability import plot_reliability_from_run
        preds = []
        for i in range(50):
            true_label = (i % 10) + 1
            dist = [0.1] * 10
            preds.append({
                "item_id": f"item_{i:03d}",
                "model": "test_model",
                "expert_hard_target": true_label,
                "pred_distribution": dist,
                "calibration_objective": "rps",
            })
        path = tmp_path / "predictions.jsonl"
        with open(path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        fig = plot_reliability_from_run(tmp_path, objective="rps")
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestAgreement:
    @pytest.fixture
    def agreement_data(self):
        return {
            "model_a": {"kappa": 0.72, "alpha": 0.68, "spearman_rho": 0.75,
                         "kappa_ci": [0.65, 0.79], "spearman_ci": [0.68, 0.82]},
            "model_b": {"kappa": 0.60, "alpha": 0.55, "spearman_rho": 0.63,
                         "kappa_ci": [0.52, 0.68], "spearman_ci": [0.55, 0.71]},
        }

    def test_plot_agreement_returns_figure(self, agreement_data):
        from src.figures.agreement import plot_agreement
        fig = plot_agreement(agreement_data)
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_agreement_has_bars_per_metric(self, agreement_data):
        from src.figures.agreement import plot_agreement
        fig = plot_agreement(agreement_data)
        ax = fig.axes[0]
        # 2 models × 3 metrics (kappa, alpha, spearman_rho) = 6 bars
        assert len(ax.patches) == 6
        plt.close(fig)

    def test_plot_agreement_with_baseline(self, agreement_data):
        from src.figures.agreement import plot_agreement
        baseline = {"kappa": 0.85, "alpha": 0.80, "spearman_rho": 0.88}
        fig = plot_agreement(agreement_data, baseline=baseline)
        ax = fig.axes[0]
        # One dashed line per metric (3 total), each with its own legend entry
        hlines = [l for l in ax.lines if len(l.get_xdata()) == 2]
        assert len(hlines) == 3
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        ee_entries = [t for t in legend_texts if "Expert–Expert" in t]
        assert len(ee_entries) == 3
        plt.close(fig)

    def test_plot_agreement_from_run(self, tmp_path):
        from src.figures.agreement import plot_agreement_from_run
        agreement = {
            "baseline": {
                "expert_expert": {"kappa": 0.85, "alpha": 0.80, "spearman_rho": 0.88},
            },
            "temperature/rps": {
                "expert_model": {
                    "model_a": {"kappa": 0.72, "alpha": 0.68, "spearman_rho": 0.75},
                },
            },
        }
        (tmp_path / "agreement.json").write_text(json.dumps(agreement))
        fig = plot_agreement_from_run(tmp_path, objective="temperature/rps")
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        assert len(ax.patches) >= 3  # 1 model × 3 metrics
        plt.close(fig)

    def test_plot_crowd_agreement_from_run(self, tmp_path):
        from src.figures.agreement import plot_crowd_agreement_from_run
        agreement = {
            "baseline": {
                "crowd_expert": {"kappa": 0.70, "alpha": 0.65, "spearman_rho": 0.72},
            },
            "rps": {
                "crowd_model": {
                    "model_a": {"kappa": 0.55, "alpha": 0.50, "spearman_rho": 0.58},
                },
            },
        }
        (tmp_path / "agreement.json").write_text(json.dumps(agreement))
        fig = plot_crowd_agreement_from_run(tmp_path, objective="rps")
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        assert len(ax.patches) >= 3
        plt.close(fig)

    def test_plot_crowd_agreement_returns_none_when_no_data(self, tmp_path):
        from src.figures.agreement import plot_crowd_agreement_from_run
        agreement = {"rps": {"expert_model": {"model_a": {"kappa": 0.5}}}}
        (tmp_path / "agreement.json").write_text(json.dumps(agreement))
        result = plot_crowd_agreement_from_run(tmp_path, objective="rps")
        assert result is None


class TestScoreDistribution:
    @pytest.fixture
    def sample_run(self, tmp_path):
        """Write predictions.jsonl with pred_median and expert_hard_target."""
        preds = []
        for i in range(60):
            for model in ("model_a", "model_b"):
                # model_a predicts mostly 4-6, model_b predicts mostly 7-9
                pred = (i % 3) + 4 if model == "model_a" else (i % 3) + 7
                true_label = (i % 10) + 1
                preds.append({
                    "item_id": f"item_{i:03d}",
                    "model": model,
                    "pred_median": pred,
                    "expert_hard_target": true_label,
                    "pred_distribution": [0.1] * 10,
                    "calibration_objective": "rps",
                })
        path = tmp_path / "predictions.jsonl"
        with open(path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        return tmp_path

    def test_load_score_distributions(self, sample_run):
        from src.figures.score_distribution import load_score_distributions
        data = load_score_distributions(sample_run / "predictions.jsonl", objective="rps")
        assert "ground_truth" in data
        assert "model_a" in data and "model_b" in data
        assert len(data["ground_truth"]) == 10  # scores 1-10

    def test_distributions_sum_to_one(self, sample_run):
        from src.figures.score_distribution import load_score_distributions
        data = load_score_distributions(sample_run / "predictions.jsonl", objective="rps")
        for name, dist in data.items():
            assert pytest.approx(sum(dist), abs=1e-6) == 1.0

    def test_plot_returns_figure(self, sample_run):
        from src.figures.score_distribution import plot_score_distribution_from_run
        fig = plot_score_distribution_from_run(sample_run, objective="rps")
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_has_one_subplot_per_model(self, sample_run):
        from src.figures.score_distribution import load_score_distributions, plot_score_distribution
        data = load_score_distributions(sample_run / "predictions.jsonl", objective="rps")
        fig = plot_score_distribution(data)
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(visible) == 2  # 2 models
        for ax in visible:
            # Each subplot has ground truth bars + model bars = 20 patches (10 each)
            assert len(ax.patches) == 20
        plt.close(fig)

    def test_plot_empty_data(self):
        from src.figures.score_distribution import plot_score_distribution
        fig = plot_score_distribution({})
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestLeaderboard:
    @pytest.fixture
    def sample_metrics(self):
        """Synthetic metrics.json structure for two models."""
        return {
            "model_a": {
                "greedy": {"mae": 1.8, "accuracy": 0.30},
                "rps": {
                    "mae": 1.2, "accuracy": 0.45, "rps": 0.14,
                    "wasserstein_1": 0.9, "tau": 0.8,
                    "mae_ci": [1.0, 1.4], "rps_ci": [0.12, 0.16],
                    "wasserstein_1_ci": [0.7, 1.1],
                },
                "uncalibrated": {
                    "mae": 1.5, "accuracy": 0.38, "rps": 0.18,
                    "wasserstein_1": 1.1, "tau": 1.0,
                },
            },
            "model_b": {
                "greedy": {"mae": 2.0, "accuracy": 0.25},
                "rps": {
                    "mae": 1.4, "accuracy": 0.40, "rps": 0.16,
                    "wasserstein_1": 1.0, "tau": 0.9,
                    "mae_ci": [1.2, 1.6], "rps_ci": [0.14, 0.18],
                    "wasserstein_1_ci": [0.8, 1.2],
                },
                "uncalibrated": {
                    "mae": 1.7, "accuracy": 0.33, "rps": 0.20,
                    "wasserstein_1": 1.3, "tau": 1.0,
                },
            },
        }

    def test_plot_leaderboard_returns_figure(self, sample_metrics):
        from src.figures.leaderboard import plot_leaderboard
        fig = plot_leaderboard(sample_metrics, metrics=["rps", "wasserstein_1", "mae"])
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_leaderboard_has_n_panels(self, sample_metrics):
        from src.figures.leaderboard import plot_leaderboard
        fig = plot_leaderboard(sample_metrics, metrics=["rps", "wasserstein_1", "mae"])
        assert len(fig.axes) == 3
        plt.close(fig)

    def test_select_best_objective_per_model(self, sample_metrics):
        from src.figures.leaderboard import select_best_objective
        best = select_best_objective(sample_metrics, rank_metric="rps")
        assert best["model_a"]["objective"] == "rps"
        assert best["model_a"]["rps"] == pytest.approx(0.14)

    def test_plot_leaderboard_from_run(self, tmp_path, sample_metrics):
        from src.figures.leaderboard import plot_leaderboard_from_run
        (tmp_path / "metrics.json").write_text(json.dumps(sample_metrics))
        fig = plot_leaderboard_from_run(tmp_path, metrics=["rps", "mae"])
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestSharpness:
    @pytest.fixture
    def sample_predictions(self, tmp_path):
        """Write predictions.jsonl with confidence fields for two models."""
        preds = []
        for i in range(30):
            for model in ("model_a", "model_b"):
                top_p = 0.7 + 0.02 * (i % 5) if model == "model_a" else 0.4 + 0.03 * (i % 5)
                var = 0.5 + 0.1 * (i % 4) if model == "model_a" else 1.5 + 0.2 * (i % 4)
                lo, hi = (4, 6) if model == "model_a" else (2, 8)
                preds.append({
                    "item_id": f"item_{i:03d}",
                    "model": model,
                    "split": "test",
                    "top_prob": top_p,
                    "ordinal_variance": var,
                    "central_interval_80": [lo, hi],
                    "pred_distribution": [0.1] * 10,
                    "expert_hard_target": (i % 10) + 1,
                    "calibration_objective": "rps",
                })
        path = tmp_path / "predictions.jsonl"
        with open(path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        return tmp_path

    def test_load_sharpness_data_returns_per_model_arrays(self, sample_predictions):
        from src.figures.sharpness import load_sharpness_data
        data = load_sharpness_data(sample_predictions / "predictions.jsonl", objective="rps")
        assert set(data.keys()) == {"model_a", "model_b"}
        for model in ("model_a", "model_b"):
            assert "top_prob" in data[model]
            assert "ordinal_variance" in data[model]
            assert "interval_width_80" in data[model]
            assert len(data[model]["top_prob"]) == 30

    def test_plot_sharpness_returns_figure(self, sample_predictions):
        from src.figures.sharpness import load_sharpness_data, plot_sharpness
        data = load_sharpness_data(sample_predictions / "predictions.jsonl", objective="rps")
        fig = plot_sharpness(data)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 3
        plt.close(fig)

    def test_plot_sharpness_from_run(self, sample_predictions):
        from src.figures.sharpness import plot_sharpness_from_run
        fig = plot_sharpness_from_run(sample_predictions, objective="rps")
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 3
        plt.close(fig)

    def test_plot_sharpness_empty_data(self):
        from src.figures.sharpness import plot_sharpness
        fig = plot_sharpness({})
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_sharpness_constant_values_no_crash(self):
        """Constant per-model values (zero variance) must not crash KDE."""
        from src.figures.sharpness import plot_sharpness
        data = {
            "model_a": {
                "top_prob": [0.5] * 20,
                "ordinal_variance": [1.0] * 20,
                "interval_width_80": [4] * 20,
            },
        }
        fig = plot_sharpness(data)
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_violin_bodies_match_model_count(self, sample_predictions):
        from src.figures.sharpness import load_sharpness_data, plot_sharpness
        data = load_sharpness_data(sample_predictions / "predictions.jsonl", objective="rps")
        fig = plot_sharpness(data)
        for ax in fig.axes:
            # Each violin has a body PolyCollection
            assert len(ax.collections) >= 2  # one violin body per model
        plt.close(fig)


class TestCalibrationConfidence:
    @pytest.fixture
    def sample_run(self, tmp_path):
        """Write metrics.json + predictions.jsonl for two models."""
        metrics = {
            "model_a": {
                "rps": {"ece": 0.05, "ace": 0.04, "sce": 0.06},
                "uncalibrated": {"ece": 0.10, "ace": 0.09, "sce": 0.11},
            },
            "model_b": {
                "rps": {"ece": 0.15, "ace": 0.12, "sce": 0.18},
                "uncalibrated": {"ece": 0.20, "ace": 0.18, "sce": 0.22},
            },
        }
        (tmp_path / "metrics.json").write_text(json.dumps(metrics))
        preds = []
        for i in range(30):
            for model, tp, w1, lo, hi in [
                ("model_a", 0.7 + 0.01 * (i % 5), 0.85 + 0.01 * (i % 3), 4, 6),
                ("model_b", 0.5 + 0.02 * (i % 5), 0.65 + 0.02 * (i % 3), 3, 8),
            ]:
                preds.append({
                    "item_id": f"item_{i:03d}",
                    "model": model,
                    "top_prob": tp,
                    "within_1_prob": w1,
                    "central_interval_80": [lo, hi],
                    "ordinal_variance": 1.0,
                    "pred_distribution": [0.1] * 10,
                    "expert_hard_target": (i % 10) + 1,
                    "calibration_objective": "rps",
                })
        path = tmp_path / "predictions.jsonl"
        with open(path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        return tmp_path

    def test_load_calibration_confidence_data(self, sample_run):
        from src.figures.calibration_confidence import load_calibration_confidence_data
        data = load_calibration_confidence_data(sample_run, objective="rps")
        assert set(data.keys()) == {"model_a", "model_b"}
        for m in data.values():
            assert "ece" in m and "ace" in m and "sce" in m
            assert "mean_top_prob" in m
            assert "mean_within_1_prob" in m
            assert "mean_interval_width_80" in m

    def test_plot_returns_figure_with_correct_panel_count(self, sample_run):
        from src.figures.calibration_confidence import (
            load_calibration_confidence_data, plot_calibration_confidence,
        )
        data = load_calibration_confidence_data(sample_run, objective="rps")
        # 3 cal metrics × 3 confidence metrics = 9 panels
        fig = plot_calibration_confidence(data)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 9
        plt.close(fig)

    def test_plot_from_run(self, sample_run):
        from src.figures.calibration_confidence import plot_calibration_confidence_from_run
        fig = plot_calibration_confidence_from_run(sample_run, objective="rps")
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_empty_data(self):
        from src.figures.calibration_confidence import plot_calibration_confidence
        fig = plot_calibration_confidence({})
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_each_panel_has_one_point_per_model(self, sample_run):
        from src.figures.calibration_confidence import (
            load_calibration_confidence_data, plot_calibration_confidence,
        )
        data = load_calibration_confidence_data(sample_run, objective="rps")
        fig = plot_calibration_confidence(data)
        for ax in fig.axes:
            # scatter returns a PathCollection
            collections = [c for c in ax.collections if len(c.get_offsets()) > 0]
            if collections:
                assert len(collections[0].get_offsets()) == 2  # 2 models
        plt.close(fig)

    def test_model_labels_annotated(self, sample_run):
        from src.figures.calibration_confidence import (
            load_calibration_confidence_data, plot_calibration_confidence,
        )
        data = load_calibration_confidence_data(sample_run, objective="rps")
        fig = plot_calibration_confidence(data)
        # First panel should have text annotations for model names
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert "model_a" in texts
        assert "model_b" in texts
        plt.close(fig)


class TestTrajectoryExpected:
    @pytest.fixture
    def dist_data(self):
        """Trajectory data with distributions for 3 turns, label_min=1, K=5."""
        return {
            "turn_ids": [1, 2, 3],
            "sentences": ["a", "b", "c"],
            "models": {"model_a": [5, 3, 4]},
            "distributions": {
                "model_a": [
                    [0.0, 0.0, 0.0, 0.1, 0.9],  # mu ~ 4.9
                    [0.1, 0.8, 0.1, 0.0, 0.0],  # mu ~ 2.0
                    [0.0, 0.0, 0.3, 0.5, 0.2],  # mu ~ 3.9
                ],
            },
        }

    def test_expected_returns_figure(self, dist_data):
        from src.figures.trajectory import plot_trajectory_expected
        fig = plot_trajectory_expected(dist_data, label_min=1)
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        # Should have 1 line (model_a)
        assert len(ax.get_lines()) >= 1
        plt.close(fig)

    def test_expected_has_fill_between(self, dist_data):
        from src.figures.trajectory import plot_trajectory_expected
        fig = plot_trajectory_expected(dist_data, label_min=1)
        ax = fig.axes[0]
        # fill_between creates PolyCollection
        assert len(ax.collections) >= 1
        plt.close(fig)

    def test_expected_skips_none_dists(self):
        from src.figures.trajectory import plot_trajectory_expected
        data = {
            "turn_ids": [1, 2, 3],
            "sentences": ["a", "b", "c"],
            "models": {"m": [None, 3, None]},
            "distributions": {
                "m": [None, [0.0, 0.0, 1.0], None],
            },
        }
        fig = plot_trajectory_expected(data, label_min=1)
        ax = fig.axes[0]
        lines = ax.get_lines()
        assert len(lines) == 1
        assert len(lines[0].get_xdata()) == 1  # only turn 2
        plt.close(fig)

    def test_expected_with_true_scores(self, dist_data):
        from src.figures.trajectory import plot_trajectory_expected
        dist_data["true_scores"] = [5, 2, 4]
        fig = plot_trajectory_expected(dist_data, label_min=1)
        ax = fig.axes[0]
        # Expert line + model line = 2
        assert len(ax.get_lines()) == 2
        plt.close(fig)

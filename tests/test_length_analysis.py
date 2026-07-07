from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import json
import pytest
from pathlib import Path


class TestLengthBinning:
    def test_compute_length_bins_terciles(self):
        from src.analysis.length_binning import compute_length_bins
        # 9 sentences: 3 short (1-2 words), 3 medium (5-6 words), 3 long (10+ words)
        sentences = [
            "hello", "hi there", "yo",
            "this is a medium sentence", "another medium length one", "five words here now ok",
            "this is a very long sentence with many many words in it",
            "another extremely long sentence that has lots of words to count",
            "yet another long one with plenty of words for testing purposes",
        ]
        bins = compute_length_bins(sentences)
        assert len(bins) == 9
        assert bins[0] == "Short"
        assert bins[3] == "Medium"
        assert bins[6] == "Long"
        assert set(bins) == {"Short", "Medium", "Long"}

    def test_compute_length_bins_all_same_length(self):
        from src.analysis.length_binning import compute_length_bins
        sentences = ["one two three"] * 9
        bins = compute_length_bins(sentences)
        # All same length → all in same bin (Short, since <= 33rd percentile)
        assert len(set(bins)) == 1

    def test_load_length_data_returns_per_bin_metrics(self, tmp_path):
        from src.analysis.length_binning import load_length_data
        # Create reference.csv with varied sentence lengths
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(
                f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n"
                for i in range(30)
            )
        )
        # Create predictions.jsonl
        preds = []
        for i in range(30):
            for model in ("model_a", "model_b"):
                preds.append({
                    "item_id": f"item_{i:03d}",
                    "model": model,
                    "pred_median": (i % 10) + 1,
                    "expert_hard_target": (i % 10) + 1,
                    "top_prob": 0.5 + 0.01 * i,
                    "ordinal_variance": 1.0 + 0.1 * i,
                    "pred_distribution": [0.1] * 10,
                    "expert_soft_target": [0.1] * 10,
                    "calibration_objective": "rps",
                })
        pred_path = tmp_path / "predictions.jsonl"
        with open(pred_path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        data = load_length_data(pred_path, ref, objective="rps")
        assert "model_a" in data
        assert "model_b" in data
        for model in ("model_a", "model_b"):
            assert set(data[model].keys()) == {"Short", "Medium", "Long"}
            for bin_label, metrics in data[model].items():
                assert "mae" in metrics
                assert "rps" in metrics
                assert "mean_top_prob" in metrics
                assert "mean_ordinal_variance" in metrics
                assert "count" in metrics
                assert metrics["count"] > 0

    def test_load_length_data_wrong_objective_returns_empty(self, tmp_path):
        from src.analysis.length_binning import load_length_data
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * (i + 1)}\n" for i in range(10))
        )
        preds = []
        for i in range(10):
            preds.append({
                "item_id": f"item_{i:03d}",
                "model": "model_a",
                "pred_median": (i % 10) + 1,
                "expert_hard_target": (i % 10) + 1,
                "calibration_objective": "wasserstein",
            })
        pred_path = tmp_path / "predictions.jsonl"
        with open(pred_path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        data = load_length_data(pred_path, ref, objective="rps")
        assert data == {}

    def test_load_length_data_rps_uses_hard_target(self, tmp_path):
        from src.analysis.length_binning import load_length_data
        ref = tmp_path / "reference.csv"
        ref.write_text("item_id,sentences\nitem_001,short text\n")

        pred = {
            "item_id": "item_001",
            "model": "model_a",
            "pred_median": 5,
            "expert_hard_target": 5,
            "pred_distribution": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "expert_soft_target": [0.0, 0.0, 0.0, 0.4, 0.2, 0.4, 0.0, 0.0, 0.0, 0.0],
            "calibration_objective": "rps",
        }
        pred_path = tmp_path / "predictions.jsonl"
        pred_path.write_text(json.dumps(pred) + "\n")

        data = load_length_data(pred_path, ref, objective="rps")
        assert data["model_a"]["Short"]["rps"] == pytest.approx(0.0)


class TestLengthFigures:
    @pytest.fixture
    def sample_length_data(self):
        """Per-bin per-model metrics for 2 models."""
        return {
            "model_a": {
                "Short": {"mae": 2.1, "rps": 0.18, "mean_top_prob": 0.6, "mean_ordinal_variance": 1.5, "count": 20},
                "Medium": {"mae": 1.5, "rps": 0.12, "mean_top_prob": 0.7, "mean_ordinal_variance": 1.0, "count": 20},
                "Long": {"mae": 1.2, "rps": 0.10, "mean_top_prob": 0.75, "mean_ordinal_variance": 0.8, "count": 20},
            },
            "model_b": {
                "Short": {"mae": 2.5, "rps": 0.22, "mean_top_prob": 0.5, "mean_ordinal_variance": 2.0, "count": 20},
                "Medium": {"mae": 1.8, "rps": 0.15, "mean_top_prob": 0.65, "mean_ordinal_variance": 1.3, "count": 20},
                "Long": {"mae": 1.4, "rps": 0.11, "mean_top_prob": 0.72, "mean_ordinal_variance": 0.9, "count": 20},
            },
        }

    def test_plot_length_mae_returns_figure(self, sample_length_data):
        from src.figures.length_analysis import plot_length_mae
        fig = plot_length_mae(sample_length_data)
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_length_agreement_returns_figure(self):
        from src.figures.length_analysis import plot_length_agreement
        _m = {"kappa": 0.5, "spearman_rho": 0.6, "alpha": 0.4}
        data = {
            "model_a": {"Short": _m, "Medium": _m, "Long": _m},
            "model_b": {"Short": _m, "Medium": _m, "Long": _m},
            "expert_expert": {"Short": _m, "Medium": _m, "Long": _m},
        }
        for metric in ("kappa", "spearman_rho", "alpha"):
            fig = plot_length_agreement(data, metric=metric)
            assert isinstance(fig, Figure)
            plt.close(fig)

    def test_plot_length_confidence_returns_two_figures(self, sample_length_data):
        from src.figures.length_analysis import plot_length_confidence
        fig_tp, fig_ov = plot_length_confidence(sample_length_data)
        assert isinstance(fig_tp, Figure)
        assert isinstance(fig_ov, Figure)
        # one subplot per model (sample_length_data has 2 models)
        assert len(fig_tp.axes) == 2
        assert len(fig_ov.axes) == 2
        plt.close(fig_tp)
        plt.close(fig_ov)

    def test_plot_length_heatmap_returns_figure(self, sample_length_data):
        from src.figures.length_analysis import plot_length_heatmap
        fig = plot_length_heatmap(sample_length_data)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2  # MAE panel + RPS panel
        plt.close(fig)

    def test_plot_length_mae_empty_data(self):
        from src.figures.length_analysis import plot_length_mae
        fig = plot_length_mae({})
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_length_from_run(self, tmp_path):
        """Integration: run_dir + reference_path → data loading → figure."""
        from src.figures.length_analysis import plot_length_mae_from_run
        import json

        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n" for i in range(30))
        )
        preds = []
        for i in range(30):
            preds.append({
                "item_id": f"item_{i:03d}", "model": "m",
                "pred_median": (i % 10) + 1, "expert_hard_target": (i % 10) + 1,
                "top_prob": 0.5, "ordinal_variance": 1.0,
                "pred_distribution": [0.1] * 10, "expert_soft_target": [0.1] * 10,
                "calibration_objective": "rps",
            })
        with open(tmp_path / "predictions.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        fig = plot_length_mae_from_run(tmp_path, ref, objective="rps")
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_length_mae_bin_order_enforced(self):
        from src.figures.length_analysis import plot_length_mae
        # Bins intentionally in non-alphabetical order
        data = {
            "m": {
                "Long": {"mae": 1.0, "rps": 0.1, "mean_top_prob": 0.7, "mean_ordinal_variance": 0.8, "count": 10},
                "Short": {"mae": 2.0, "rps": 0.2, "mean_top_prob": 0.5, "mean_ordinal_variance": 1.5, "count": 10},
                "Medium": {"mae": 1.5, "rps": 0.15, "mean_top_prob": 0.6, "mean_ordinal_variance": 1.0, "count": 10},
            }
        }
        fig = plot_length_mae(data)
        ax = fig.axes[0]
        # x-tick labels should always be Short, Medium, Long regardless of dict order
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["Short", "Medium", "Long"]
        plt.close(fig)

    def test_plot_length_agreement_empty_data(self):
        from src.figures.length_analysis import plot_length_agreement
        fig = plot_length_agreement({})
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_length_confidence_empty_data(self):
        from src.figures.length_analysis import plot_length_confidence
        fig_tp, fig_ov = plot_length_confidence({})
        assert isinstance(fig_tp, Figure)
        assert isinstance(fig_ov, Figure)
        plt.close(fig_tp)
        plt.close(fig_ov)

    def test_plot_length_heatmap_empty_data(self):
        from src.figures.length_analysis import plot_length_heatmap
        fig = plot_length_heatmap({})
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2  # MAE + RPS panels even when empty
        plt.close(fig)


class TestLengthAgreementData:
    def test_load_length_agreement_data_returns_per_bin_kappa(self, tmp_path):
        from src.analysis.length_binning import load_length_agreement_data
        # Create reference.csv
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n" for i in range(30))
        )
        # Create predictions
        import json
        preds = []
        for i in range(30):
            preds.append({
                "item_id": f"item_{i:03d}", "model": "m",
                "pred_median": (i % 5) + 1, "expert_hard_target": (i % 5) + 2,
                "calibration_objective": "rps",
            })
        pred_path = tmp_path / "predictions.jsonl"
        with open(pred_path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        data = load_length_agreement_data(pred_path, ref, expert_paths=[], objective="rps")
        assert "m" in data
        assert "expert_expert" in data
        for bin_label in ["Short", "Medium", "Long"]:
            assert bin_label in data["m"]
            assert bin_label in data["expert_expert"]
            # No expert CSVs → all metrics None
            assert data["expert_expert"][bin_label]["kappa"] is None
            # Model bins should have metric dicts
            assert "kappa" in data["m"][bin_label]
            assert "spearman_rho" in data["m"][bin_label]
            assert "alpha" in data["m"][bin_label]

    def test_load_length_agreement_expert_expert_kappa(self, tmp_path):
        from src.analysis.length_binning import load_length_agreement_data
        import json
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n" for i in range(30))
        )
        # Create 2 expert CSVs with slightly different scores
        expert1 = tmp_path / "expert1.csv"
        expert2 = tmp_path / "expert2.csv"
        rows1 = "item_id,score\n" + "".join(f"item_{i:03d},{(i % 5) + 1}\n" for i in range(30))
        rows2 = "item_id,score\n" + "".join(f"item_{i:03d},{(i % 5) + 2}\n" for i in range(30))
        expert1.write_text(rows1)
        expert2.write_text(rows2)
        preds = []
        for i in range(30):
            preds.append({
                "item_id": f"item_{i:03d}", "model": "m",
                "pred_median": (i % 5) + 1, "expert_hard_target": (i % 5) + 1,
                "calibration_objective": "rps",
            })
        pred_path = tmp_path / "predictions.jsonl"
        with open(pred_path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        data = load_length_agreement_data(pred_path, ref, [expert1, expert2], objective="rps")
        # Expert-expert metrics should be dicts with non-None values for bins with enough items
        non_none = [v for v in data["expert_expert"].values() if v.get("kappa") is not None]
        assert len(non_none) > 0
        # All three metrics present
        for bin_data in data["expert_expert"].values():
            assert "kappa" in bin_data
            assert "spearman_rho" in bin_data
            assert "alpha" in bin_data

    def test_plot_length_agreement_kappa_returns_figure(self):
        from src.figures.length_analysis import plot_length_agreement
        _m = {"kappa": 0.5, "spearman_rho": 0.6, "alpha": 0.4}
        data = {
            "model_a": {"Short": _m, "Medium": _m, "Long": _m},
            "expert_expert": {"Short": _m, "Medium": _m, "Long": _m},
        }
        fig = plot_length_agreement(data, metric="kappa")
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_length_agreement_no_expert_baseline(self):
        from src.figures.length_analysis import plot_length_agreement
        _none = {"kappa": None, "spearman_rho": None, "alpha": None}
        _m = {"kappa": 0.5, "spearman_rho": 0.6, "alpha": 0.4}
        data = {
            "model_a": {"Short": _m, "Medium": _m, "Long": _m},
            "expert_expert": {"Short": _none, "Medium": _none, "Long": _none},
        }
        fig = plot_length_agreement(data)
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestOldRunFormat:
    """load_length_data with objective=None covers old runs that have no calibration_objective."""

    def _write_preds(self, path, records):
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def test_objective_none_includes_all_records(self, tmp_path):
        """objective=None → no filter on calibration_objective; returns data for all records."""
        from src.analysis.length_binning import load_length_data
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n" for i in range(30))
        )
        preds = []
        for i in range(30):
            # No calibration_objective field (old run format)
            preds.append({
                "item_id": f"item_{i:03d}", "model": "m",
                "pred_median": (i % 10) + 1, "expert_hard_target": (i % 10) + 1,
                "top_prob": 0.5, "ordinal_variance": 1.0,
                "pred_distribution": [0.1] * 10, "expert_soft_target": [0.1] * 10,
            })
        self._write_preds(tmp_path / "predictions.jsonl", preds)
        data = load_length_data(tmp_path / "predictions.jsonl", ref, objective=None)
        assert "m" in data
        assert set(data["m"].keys()) == {"Short", "Medium", "Long"}

    def test_objective_none_includes_mixed_objective_records(self, tmp_path):
        """objective=None ignores any calibration_objective values present in records."""
        from src.analysis.length_binning import load_length_data
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n" for i in range(30))
        )
        preds = []
        for i in range(30):
            preds.append({
                "item_id": f"item_{i:03d}", "model": "m",
                "pred_median": (i % 10) + 1, "expert_hard_target": (i % 10) + 1,
                "top_prob": 0.5, "ordinal_variance": 1.0,
                "pred_distribution": [0.1] * 10, "expert_soft_target": [0.1] * 10,
                "calibration_objective": "rps" if i % 2 == 0 else "wasserstein",
            })
        self._write_preds(tmp_path / "predictions.jsonl", preds)
        data = load_length_data(tmp_path / "predictions.jsonl", ref, objective=None)
        assert "m" in data
        # All 30 records included (15 rps + 15 wasserstein)
        total = sum(v["count"] for v in data["m"].values())
        assert total == 30

    def test_load_length_agreement_objective_none(self, tmp_path):
        """load_length_agreement_data with objective=None works for old run format."""
        from src.analysis.length_binning import load_length_agreement_data
        ref = tmp_path / "reference.csv"
        ref.write_text(
            "item_id,sentences\n"
            + "".join(f"item_{i:03d},{'word ' * ((i % 3) * 5 + 1)}\n" for i in range(30))
        )
        preds = []
        for i in range(30):
            preds.append({
                "item_id": f"item_{i:03d}", "model": "m",
                "pred_median": (i % 5) + 1, "expert_hard_target": (i % 5) + 2,
                # No calibration_objective
            })
        self._write_preds(tmp_path / "predictions.jsonl", preds)
        data = load_length_agreement_data(tmp_path / "predictions.jsonl", ref, expert_paths=[], objective=None)
        assert "m" in data
        assert "expert_expert" in data

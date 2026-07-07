"""Tests for LaTeX table export."""
from __future__ import annotations

from pathlib import Path
import pytest


class TestLatexExport:
    @pytest.fixture
    def sample_metrics(self):
        return {
            "model_a": {
                "rps": {"mae": 1.2, "rps": 0.14, "tau": 0.8},
                "uncalibrated": {"mae": 1.5, "rps": 0.18, "tau": 1.0},
            },
            "model_b": {
                "rps": {"mae": 1.4, "rps": 0.16, "tau": 0.9},
                "uncalibrated": {"mae": 1.7, "rps": 0.20, "tau": 1.0},
            },
        }

    def test_export_performance_latex_creates_file(self, tmp_path, sample_metrics):
        from src.reporting.reporting import export_performance_latex
        path = tmp_path / "performance.tex"
        export_performance_latex(sample_metrics, path)
        assert path.exists()

    def test_export_performance_latex_has_tabular(self, tmp_path, sample_metrics):
        from src.reporting.reporting import export_performance_latex
        path = tmp_path / "performance.tex"
        export_performance_latex(sample_metrics, path)
        content = path.read_text()
        assert "\\begin{tabular}" in content
        assert "\\end{tabular}" in content
        assert "\\toprule" in content
        assert "\\bottomrule" in content

    def test_export_performance_latex_contains_model_names(self, tmp_path, sample_metrics):
        from src.reporting.reporting import export_performance_latex
        path = tmp_path / "performance.tex"
        export_performance_latex(sample_metrics, path)
        content = path.read_text()
        assert "model\\_a" in content or "model_a" in content

    def test_export_performance_latex_with_metric_filter(self, tmp_path, sample_metrics):
        from src.reporting.reporting import export_performance_latex
        path = tmp_path / "performance.tex"
        export_performance_latex(sample_metrics, path, metric_names=["mae"])
        content = path.read_text()
        assert "mae" in content.lower()

    @pytest.fixture
    def sample_agreement(self):
        return {
            "baseline": {
                "expert_expert": {
                    "kappa": 0.65,
                    "spearman_rho": 0.72,
                    "alpha": 0.60,
                },
            },
        }

    def test_export_baseline_agreement_latex(self, tmp_path, sample_agreement):
        from src.reporting.reporting import export_baseline_agreement_latex
        path = tmp_path / "baseline.tex"
        export_baseline_agreement_latex(sample_agreement, path)
        assert path.exists()
        content = path.read_text()
        assert "\\begin{tabular}" in content
        assert "0.65" in content or "0.650" in content

    def test_export_confidence_latex_creates_file(self, tmp_path, sample_metrics):
        from src.reporting.reporting import export_confidence_latex
        path = tmp_path / "confidence.tex"
        export_confidence_latex(sample_metrics, path)
        assert path.exists()
        content = path.read_text()
        assert "\\begin{tabular}" in content
        assert "\\toprule" in content

    @pytest.fixture
    def sample_model_agreement(self):
        return {
            "rps": {
                "expert_model": {
                    "model_a": {
                        "kappa": 0.55,
                        "spearman_rho": 0.62,
                        "alpha": 0.50,
                    },
                },
            },
            "baseline": {
                "expert_expert": {
                    "kappa": 0.65,
                    "spearman_rho": 0.72,
                    "alpha": 0.60,
                },
            },
        }

    def test_export_model_agreement_latex_creates_file(self, tmp_path, sample_metrics, sample_model_agreement):
        from src.reporting.reporting import export_model_agreement_latex
        path = tmp_path / "model_agreement.tex"
        export_model_agreement_latex(sample_metrics, sample_model_agreement, path)
        assert path.exists()
        content = path.read_text()
        assert "\\begin{tabular}" in content
        assert "\\toprule" in content
        assert "\\bottomrule" in content
        assert "model\\_a" in content or "model_a" in content

    def test_export_model_agreement_latex_contains_values(self, tmp_path, sample_metrics, sample_model_agreement):
        from src.reporting.reporting import export_model_agreement_latex
        path = tmp_path / "model_agreement.tex"
        export_model_agreement_latex(sample_metrics, sample_model_agreement, path)
        content = path.read_text()
        assert "0.550" in content or "0.55" in content

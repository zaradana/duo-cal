# tests/test_cli_figure.py
"""Tests for figure and latex export CLI commands."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest


class TestFigureCLI:
    @pytest.fixture
    def run_dir(self, tmp_path):
        """Create a minimal run directory structure."""
        metrics = {
            "model_a": {
                "rps": {"mae": 1.2, "rps": 0.14, "wasserstein_1": 0.9, "tau": 0.8},
            },
        }
        (tmp_path / "metrics.json").write_text(json.dumps(metrics))

        preds = []
        for i in range(20):
            preds.append({
                "item_id": f"item_{i:03d}",
                "model": "model_a",
                "expert_hard_target": (i % 10) + 1,
                "pred_distribution": [0.1] * 10,
                "calibration_objective": "rps",
            })
        with open(tmp_path / "predictions.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

        return tmp_path

    def test_figure_command_creates_output_dir(self, run_dir):
        from src.cli.main import main
        out = run_dir / "figures"
        with patch("sys.argv", [
            "main", "figure",
            "--run-dir", str(run_dir),
            "--output-dir", str(out),
            "--figure", "leaderboard",
        ]):
            main()
        assert out.exists()
        # Single-emotion run: figures/<fig_type>/<cal_key>.{pdf,png}
        assert (out / "leaderboard" / "rps.pdf").exists()
        assert (out / "leaderboard" / "rps.png").exists()

    def test_figure_reliability_creates_files(self, run_dir):
        from src.cli.main import main
        out = run_dir / "figures"
        with patch("sys.argv", [
            "main", "figure",
            "--run-dir", str(run_dir),
            "--output-dir", str(out),
            "--figure", "reliability",
        ]):
            main()
        assert (out / "reliability" / "rps.pdf").exists()


class TestLatexExportCLI:
    @pytest.fixture
    def run_dir(self, tmp_path):
        metrics = {
            "model_a": {
                "rps": {"mae": 1.2, "rps": 0.14, "tau": 0.8},
            },
        }
        (tmp_path / "metrics.json").write_text(json.dumps(metrics))
        return tmp_path

    def test_export_latex_creates_files(self, run_dir):
        from src.cli.main import main
        with patch("sys.argv", [
            "main", "export",
            "--run-dir", str(run_dir),
            "--format", "latex",
        ]):
            main()
        assert (run_dir / "tables" / "performance.tex").exists()

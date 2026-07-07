"""Tests for analysis modules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


class TestReliabilityBinning:
    @pytest.fixture
    def predictions_path(self, tmp_path):
        """Create synthetic predictions.jsonl for testing."""
        preds = []
        for i in range(100):
            true_label = (i % 10) + 1
            dist = [0.1] * 10
            preds.append({
                "item_id": f"item_{i:03d}",
                "model": "uniform_model",
                "expert_hard_target": true_label,
                "pred_distribution": dist,
                "calibration_objective": "rps",
            })
        for i in range(100):
            true_label = (i % 10) + 1
            dist = [0.0111] * 10
            dist[true_label - 1] = 0.9
            preds.append({
                "item_id": f"item_{i:03d}",
                "model": "confident_model",
                "expert_hard_target": true_label,
                "pred_distribution": dist,
                "calibration_objective": "rps",
            })
        path = tmp_path / "predictions.jsonl"
        with open(path, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        return path

    def test_bin_reliability_returns_dict_per_model(self, predictions_path):
        from src.analysis.reliability_binning import bin_reliability
        result = bin_reliability(predictions_path, objective="rps")
        assert "uniform_model" in result
        assert "confident_model" in result

    def test_bin_reliability_has_expected_keys(self, predictions_path):
        from src.analysis.reliability_binning import bin_reliability
        result = bin_reliability(predictions_path, objective="rps")
        model_data = result["uniform_model"]
        assert "bin_centers" in model_data
        assert "empirical_freq" in model_data
        assert "counts" in model_data
        assert len(model_data["bin_centers"]) == len(model_data["empirical_freq"])

    def test_perfectly_calibrated_model_near_diagonal(self, predictions_path):
        from src.analysis.reliability_binning import bin_reliability
        result = bin_reliability(predictions_path, objective="rps")
        data = result["uniform_model"]
        for center, freq, count in zip(data["bin_centers"], data["empirical_freq"], data["counts"]):
            if count > 0:
                assert abs(freq - center) < 0.15

    def test_confident_model_high_bin_high_accuracy(self, predictions_path):
        from src.analysis.reliability_binning import bin_reliability
        result = bin_reliability(predictions_path, objective="rps")
        data = result["confident_model"]
        for center, freq, count in zip(data["bin_centers"], data["empirical_freq"], data["counts"]):
            if count > 0 and center > 0.8:
                assert freq > 0.8


class TestTrajectory:
    @pytest.fixture
    def conversation_dir(self, tmp_path):
        """Create minimal conversation dataset (legacy format)."""
        d = tmp_path / "conversation_test"
        d.mkdir()
        csv_content = (
            "turn_id,sentence,score\n"
            "1,I had a rough day.,4\n"
            "2,Nothing seems to go right.,6\n"
            "3,I feel completely stuck.,8\n"
        )
        (d / "expert1.csv").write_text(csv_content)
        return d

    @pytest.fixture
    def chat_csv(self, tmp_path):
        """Create conversation CSV with role,msg format."""
        path = tmp_path / "chat.csv"
        path.write_text(
            'role,msg\n'
            'user,"I had a rough day."\n'
            'moderator,"Tell me more about that."\n'
            'user,"Nothing seems to go right."\n'
            'user,"I feel completely stuck."\n'
            'moderator,"I understand."\n'
        )
        return path

    def test_load_conversation_returns_turns(self, conversation_dir):
        from src.analysis.trajectory import load_conversation
        turns = load_conversation(conversation_dir)
        assert len(turns) == 3
        assert turns[0]["turn_id"] == 1
        assert turns[0]["sentence"] == "I had a rough day."
        assert turns[0]["true_score"] == 4

    def test_load_conversation_sorted_by_turn(self, conversation_dir):
        from src.analysis.trajectory import load_conversation
        turns = load_conversation(conversation_dir)
        ids = [t["turn_id"] for t in turns]
        assert ids == sorted(ids)

    def test_load_conversation_role_msg_format(self, chat_csv):
        from src.analysis.trajectory import load_conversation
        turns = load_conversation(chat_csv, role_filter="user")
        assert len(turns) == 3  # only user messages
        assert turns[0]["turn_id"] == 1
        assert turns[0]["sentence"] == "I had a rough day."
        assert turns[2]["sentence"] == "I feel completely stuck."
        assert "true_score" not in turns[0]  # no score column

    def test_load_conversation_role_msg_excludes_moderator(self, chat_csv):
        from src.analysis.trajectory import load_conversation
        turns = load_conversation(chat_csv, role_filter="user")
        sentences = [t["sentence"] for t in turns]
        assert "Tell me more about that." not in sentences
        assert "I understand." not in sentences

    def test_build_trajectory_data_with_none_predictions(self):
        from src.analysis.trajectory import build_trajectory_data
        turns = [
            {"turn_id": 1, "sentence": "Hello"},
            {"turn_id": 2, "sentence": "I'm stressed"},
            {"turn_id": 3, "sentence": "Thanks"},
        ]
        preds = {"model_a": [None, 7, None]}
        data = build_trajectory_data(turns, preds)
        assert data["models"]["model_a"] == [None, 7, None]
        assert data["turn_ids"] == [1, 2, 3]
        assert "true_scores" not in data

    def test_build_trajectory_data_preserves_true_scores(self):
        from src.analysis.trajectory import build_trajectory_data
        turns = [
            {"turn_id": 1, "sentence": "Hello", "true_score": 3},
            {"turn_id": 2, "sentence": "I'm stressed", "true_score": 7},
        ]
        data = build_trajectory_data(turns, {"m": [3, 7]})
        assert data["true_scores"] == [3, 7]


class TestBuildTrajectoryTemplate:
    def test_adds_zero_not_present_to_scale(self):
        from src.cli.trajectory import _build_trajectory_template
        # Create a minimal prompt template
        import tempfile
        original = (
            "You are scoring text.\n\n"
            "Scale:\n"
            "1:2 = Low\n"
            "3:4 = High\n\n"
            "Text: {{sentence}}\n\n"
            "Return exactly one number from this set: {{label_set}}\n"
        )
        fd, path = tempfile.mkstemp(suffix=".txt")
        with open(fd, "w") as f:
            f.write(original)
        result_path = _build_trajectory_template(Path(path))
        content = result_path.read_text()
        assert "0 = Not Present" in content
        assert "MUST return 0" in content
        # Original scale labels preserved
        assert "1:2 = Low" in content
        assert "3:4 = High" in content
        # Cleanup
        Path(path).unlink()
        result_path.unlink()

    def test_works_without_scale_section(self):
        from src.cli.trajectory import _build_trajectory_template
        import tempfile
        original = "Score this text: {{sentence}}\nReturn a number.\n"
        fd, path = tempfile.mkstemp(suffix=".txt")
        with open(fd, "w") as f:
            f.write(original)
        result_path = _build_trajectory_template(Path(path))
        content = result_path.read_text()
        assert "0 = Not Present" in content
        Path(path).unlink()
        result_path.unlink()

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


def _make_submission_config():
    """Helper: build a SubmissionConfig directly (no YAML needed)."""
    from src.data.schemas import SubmissionConfig, SubmissionMetadata, SubmissionRAI
    return SubmissionConfig(
        repo="test/repo",
        license="cc-by-4.0",
        datasets_config="config/datasets.yaml",
        metadata=SubmissionMetadata(
            name="Test Dataset",
            description="A test dataset",
            language="en",
            task_categories=["text-classification"],
        ),
        rai=SubmissionRAI(
            data_collection="sourced online",
            annotator_demographics="two experts",
            known_biases="english only",
            intended_uses="benchmarking LLMs",
            prohibited_uses="clinical diagnosis",
            maintenance="maintained by team",
        ),
    )


def test_submission_config_validation(tmp_path):
    from src.data.schemas import SubmissionConfig
    yaml_content = """\
submission:
  repo: test/repo
  license: cc-by-4.0
  datasets_config: config/datasets.yaml
  metadata:
    name: "Test"
    description: "Test description"
    language: en
    task_categories:
      - text-classification
  rai:
    data_collection: "collected"
    annotator_demographics: "two experts"
    known_biases: "english only"
    intended_uses: "benchmarking"
    prohibited_uses: "diagnosis"
    maintenance: "team maintains"
"""
    p = tmp_path / "submission.yaml"
    p.write_text(yaml_content)
    config = SubmissionConfig.from_yaml(str(p))
    assert config.repo == "test/repo"
    assert config.rai.data_collection == "collected"
    assert config.metadata.task_categories == ["text-classification"]
    assert config.private is True  # default


def test_submission_config_missing_required_field(tmp_path):
    from src.data.schemas import SubmissionConfig
    yaml_content = "submission:\n  repo: test/repo\n"
    p = tmp_path / "submission.yaml"
    p.write_text(yaml_content)
    with pytest.raises(Exception):
        SubmissionConfig.from_yaml(str(p))


def test_croissant_required_fields():
    from src.data.croissant import generate_croissant
    config = _make_submission_config()
    doc = generate_croissant(config, ["sadness", "anger"])
    assert doc["@type"] == "sc:Dataset"
    assert "name" in doc
    assert "description" in doc
    assert "url" in doc
    assert "license" in doc
    assert "cr:recordSet" in doc
    # Two recordSet entries per emotion (expert + median)
    assert len(doc["cr:recordSet"]) == 4
    # URL contains repo
    assert "test/repo" in doc["url"]


def test_croissant_rai_fields():
    from src.data.croissant import generate_croissant
    config = _make_submission_config()
    doc = generate_croissant(config, ["sadness"])
    assert doc["rai:personalSensitiveInformation"] == "No"
    assert "sourced online" in doc["rai:dataCollection"]
    assert "two experts" in doc["rai:annotatorDemographics"]
    assert "english only" in doc["rai:dataBiases"]
    assert "benchmarking LLMs" in doc["rai:dataUseCases"]
    assert "clinical diagnosis" in doc["rai:dataUseCases"]
    assert "maintained by team" in doc["rai:dataReleaseMaintenancePlan"]


# ── Median computation tests ─────────────────────────────────────────────────

def _write_expert(path: Path, name: str, scores: dict) -> None:
    """Write a minimal expert CSV: item_id, sentences, score."""
    rows = [{"item_id": iid, "sentences": "x", "score": s} for iid, s in scores.items()]
    pd.DataFrame(rows).to_csv(path / name, index=False)


def test_median_single_expert(tmp_path):
    from src.cli.publish import compute_median
    d = tmp_path / "sadness"
    d.mkdir()
    _write_expert(d, "expert1.csv", {"item_001": 3, "item_002": 7})
    result = compute_median("sadness", str(tmp_path))
    assert result.loc[result.item_id == "item_001", "median_score"].iloc[0] == 3.0
    assert result.loc[result.item_id == "item_002", "median_score"].iloc[0] == 7.0


def test_median_two_experts(tmp_path):
    from src.cli.publish import compute_median
    d = tmp_path / "sadness"
    d.mkdir()
    _write_expert(d, "expert1.csv", {"item_001": 3})
    _write_expert(d, "expert2.csv", {"item_001": 5})
    result = compute_median("sadness", str(tmp_path))
    assert result.loc[result.item_id == "item_001", "median_score"].iloc[0] == 4.0


def test_median_odd_experts(tmp_path):
    from src.cli.publish import compute_median
    d = tmp_path / "sadness"
    d.mkdir()
    for i, score in enumerate([2, 4, 9], 1):
        _write_expert(d, f"expert{i}.csv", {"item_001": score})
    result = compute_median("sadness", str(tmp_path))
    assert result.loc[result.item_id == "item_001", "median_score"].iloc[0] == 4.0


def test_median_four_experts(tmp_path):
    from src.cli.publish import compute_median
    d = tmp_path / "sadness"
    d.mkdir()
    for i, score in enumerate([2, 3, 3, 4], 1):
        _write_expert(d, f"expert{i}.csv", {"item_001": score})
    result = compute_median("sadness", str(tmp_path))
    assert result.loc[result.item_id == "item_001", "median_score"].iloc[0] == 3.0


# ── Publish integration tests (mocked HF) ────────────────────────────────────

def _setup_fake_data(tmp_path: Path) -> tuple[Path, Path]:
    """Create one emotion dir + minimal datasets.yaml. Returns (data_dir, datasets_yaml)."""
    d = tmp_path / "sadness"
    d.mkdir()
    _write_expert(d, "expert1.csv", {"item_001": 3})
    _write_expert(d, "expert2.csv", {"item_001": 5})
    # reference.csv should NOT be pushed
    pd.DataFrame({"item_id": ["item_001"], "sentences": ["x"]}).to_csv(d / "reference.csv", index=False)

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    datasets_yaml = cfg_dir / "datasets.yaml"
    datasets_yaml.write_text("datasets:\n  sadness:\n    group: emotions\n")
    return tmp_path, datasets_yaml


def test_publish_pushes_correct_files(tmp_path):
    from src.cli.publish import publish_dataset
    data_dir, datasets_yaml = _setup_fake_data(tmp_path)
    config = _make_submission_config()
    config = config.model_copy(update={"datasets_config": str(datasets_yaml)})

    with patch("huggingface_hub.HfApi") as MockApi:
        mock_api = MagicMock()
        MockApi.return_value = mock_api
        publish_dataset(config, token="fake", data_dir=str(data_dir), output_dir=str(tmp_path / "out"))

    pushed = [c.kwargs["path_in_repo"] for c in mock_api.upload_file.call_args_list]
    assert "sadness/expert1.csv" in pushed
    assert "sadness/expert2.csv" in pushed
    assert "sadness/median.csv" in pushed
    assert "croissant.json" in pushed
    assert "README.md" in pushed
    assert not any("reference" in p for p in pushed)


def test_publish_saves_croissant_locally(tmp_path):
    from src.cli.publish import publish_dataset
    data_dir, datasets_yaml = _setup_fake_data(tmp_path)
    config = _make_submission_config()
    config = config.model_copy(update={"datasets_config": str(datasets_yaml)})
    out = tmp_path / "out"

    with patch("huggingface_hub.HfApi"):
        publish_dataset(config, token="fake", data_dir=str(data_dir), output_dir=str(out))

    croissant_file = out / "croissant.json"
    assert croissant_file.exists()
    doc = json.loads(croissant_file.read_text())
    assert doc["@type"] == "sc:Dataset"


def test_publish_make_public(tmp_path):
    from src.cli.publish import publish_dataset
    data_dir, datasets_yaml = _setup_fake_data(tmp_path)
    config = _make_submission_config()
    config = config.model_copy(update={"datasets_config": str(datasets_yaml)})

    with patch("huggingface_hub.HfApi") as MockApi:
        mock_api = MagicMock()
        MockApi.return_value = mock_api
        publish_dataset(config, token="fake", make_public=True, data_dir=str(data_dir), output_dir=str(tmp_path / "out"))

    mock_api.update_repo_settings.assert_called_once_with(
        repo_id="test/repo", private=False, repo_type="dataset"
    )


def test_publish_cli_missing_token(tmp_path, monkeypatch):
    """publish command exits with error when no token is available."""
    from src.cli.main import main
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # Prevent load_dotenv from re-reading HF_TOKEN from .env
    monkeypatch.setattr("src.cli.data.load_dotenv", lambda: None)
    # Write a minimal but valid submission.yaml
    sub_yaml = tmp_path / "submission.yaml"
    sub_yaml.write_text("""\
submission:
  repo: test/repo
  license: cc-by-4.0
  datasets_config: config/datasets.yaml
  metadata:
    name: "T"
    description: "d"
    language: en
    task_categories: [text-classification]
  rai:
    data_collection: c
    annotator_demographics: a
    known_biases: b
    intended_uses: u
    prohibited_uses: p
    maintenance: m
""")
    monkeypatch.setattr(sys, "argv", ["main", "publish", "--config", str(sub_yaml)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0

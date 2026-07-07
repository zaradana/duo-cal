"""Prepare and publish emotions datasets to HuggingFace for NeurIPS submission."""
from __future__ import annotations

import glob
import io
import json
import os
from pathlib import Path

import pandas as pd
import yaml
from src.core.logger import get_logger
from src.data.schemas import SubmissionConfig
from src.data.croissant import generate_croissant, to_json

logger = get_logger(__name__)


def compute_median(emotion: str, data_dir: str = "data") -> pd.DataFrame:
    """Load all expert*.csv for an emotion and compute per-item median score.

    Returns a DataFrame with columns: item_id, sentences, median_score.
    Delegates to src.data.reference.compute_median.
    """
    from src.data.reference import compute_median as _compute_median
    return _compute_median(Path(data_dir) / emotion)


def _load_emotions(datasets_config: str) -> list[str]:
    """Return emotion names where group == 'emotions', sorted for determinism."""
    with open(datasets_config) as f:
        data = yaml.safe_load(f)
    return sorted(
        name
        for name, cfg in data["datasets"].items()
        if isinstance(cfg, dict) and cfg.get("group") == "emotions"
    )


def _generate_readme(config: SubmissionConfig, emotions: list[str]) -> str:
    """Generate HuggingFace dataset card (YAML front matter + markdown body)."""
    task_lines = "".join(f"- {t}\n" for t in config.metadata.task_categories)

    # Build configs block so HF Dataset Preview shows median.csv per emotion
    configs_lines = "configs:\n"
    for i, emotion in enumerate(emotions):
        configs_lines += f"- config_name: {emotion}\n"
        if i == 0:
            configs_lines += "  default: true\n"
        configs_lines += (
            "  data_files:\n"
            f"  - split: train\n"
            f"    path: {emotion}/median.csv\n"
        )

    front_matter = (
        "---\n"
        f"pretty_name: \"{config.metadata.name}\"\n"
        f"license: {config.license}\n"
        "language:\n"
        f"- {config.metadata.language}\n"
        "task_categories:\n"
        f"{task_lines}"
        f"{configs_lines}"
        "---\n\n"
    )
    body = f"# {config.metadata.name}\n\n{config.metadata.description.strip()}\n\n"
    body += "## Dataset Structure\n\n"
    body += "| Emotion | Files |\n|---------|-------|\n"
    for emotion in emotions:
        body += f"| {emotion} | expert*.csv, median.csv |\n"
    return front_matter + body


def publish_dataset(
    config: SubmissionConfig,
    token: str,
    make_public: bool = False,
    data_dir: str = "data",
    output_dir: str = "output/submission",
) -> None:
    """Prepare emotion data and push to HuggingFace.

    For each emotion:
      - Globs all expert*.csv, computes median.csv, writes it locally
      - Pushes expert*.csv + median.csv to HF via upload_file (not upload_folder,
        to avoid including reference.csv or other non-annotation files)

    Also pushes croissant.json and README.md, and saves croissant.json locally
    for attachment to the OpenReview submission.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(
        repo_id=config.repo,
        repo_type="dataset",
        private=config.private,
        exist_ok=True,
    )

    emotions = _load_emotions(config.datasets_config)

    for emotion in emotions:
        # Compute and save median locally
        median_df = compute_median(emotion, data_dir)
        median_path = Path(data_dir) / emotion / "median.csv"
        median_df.to_csv(median_path, index=False)

        # Push expert*.csv files individually
        for expert_file in sorted(glob.glob(str(Path(data_dir) / emotion / "expert[0-9]*.csv"))):
            api.upload_file(
                path_or_fileobj=expert_file,
                path_in_repo=f"{emotion}/{Path(expert_file).name}",
                repo_id=config.repo,
                repo_type="dataset",
            )

        # Push median.csv
        api.upload_file(
            path_or_fileobj=str(median_path),
            path_in_repo=f"{emotion}/median.csv",
            repo_id=config.repo,
            repo_type="dataset",
        )

    # Generate Croissant metadata
    croissant_doc = generate_croissant(config, emotions)
    croissant_json = to_json(croissant_doc)

    # Save croissant.json locally (attach to OpenReview)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    local_croissant = Path(output_dir) / "croissant.json"
    local_croissant.write_text(croissant_json)

    # Push croissant.json to HF
    api.upload_file(
        path_or_fileobj=io.BytesIO(croissant_json.encode()),
        path_in_repo="croissant.json",
        repo_id=config.repo,
        repo_type="dataset",
    )

    # Push README.md dataset card
    api.upload_file(
        path_or_fileobj=io.BytesIO(_generate_readme(config, emotions).encode()),
        path_in_repo="README.md",
        repo_id=config.repo,
        repo_type="dataset",
    )

    if make_public:
        api.update_repo_settings(
            repo_id=config.repo,
            private=False,
            repo_type="dataset",
        )

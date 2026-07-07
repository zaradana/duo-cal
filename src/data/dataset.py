from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.core.logger import get_logger
from src.data.schemas import EmotionRegistry

logger = get_logger(__name__)


def _empirical_dist(vals: list[int], label_min: int, label_max: int) -> list[float]:
    """Bin-count and normalize a list of integer ratings into a probability distribution."""
    k = label_max - label_min + 1
    counts = [0.0] * k
    for v in vals:
        counts[v - label_min] += 1.0
    total = sum(counts)
    return [c / total for c in counts]


@dataclass
class EmotionItem:
    item_id: str
    sentence: str
    emotion: str
    split: str  # "val" or "test"
    label_min: int = 1
    label_max: int = 10
    expert_ratings: dict[str, int] = field(default_factory=dict)
    crowd_ratings: dict[str, int] = field(default_factory=dict)

    @property
    def label_k(self) -> int:
        return self.label_max - self.label_min + 1

    def hard_expert_target(self) -> int:
        """Median of expert ratings."""
        vals = list(self.expert_ratings.values())
        return int(statistics.median(vals))

    def soft_expert_target(self) -> list[float]:
        """Empirical distribution over labels from expert ratings."""
        return _empirical_dist(list(self.expert_ratings.values()), self.label_min, self.label_max)

    def hard_crowd_target(self) -> int | None:
        if not self.crowd_ratings:
            return None
        return int(statistics.median(self.crowd_ratings.values()))


def select_exemplars(
    items: list[EmotionItem],
    label_min: int,
    label_max: int,
    seed: int = 42,
    emotion_dir: Path | None = None,
) -> tuple[list[dict], list[EmotionItem]]:
    """Pick one exemplar per score level from median.csv, return (exemplars, remaining).

    If emotion_dir is provided and has expert CSVs, uses median.csv (creating it
    if needed) for score assignment. Falls back to hard_expert_target() otherwise.
    Deterministic selection via seed. Skips levels with no items.

    Returns:
        exemplars: list of {"item": EmotionItem, "score": int} dicts
        remaining: items not selected as exemplars
    """
    rng = random.Random(seed)

    # Try to load median scores from median.csv
    median_scores: dict[str, int] | None = None
    if emotion_dir is not None:
        try:
            from src.data.reference import ensure_median
            median_path = ensure_median(emotion_dir)
            import pandas as pd
            df = pd.read_csv(median_path)
            median_scores = dict(zip(df["item_id"].astype(str), df["median_score"].astype(int)))
        except FileNotFoundError:
            pass  # no expert CSVs — fall back to item ratings

    by_score: dict[int, list[tuple[EmotionItem, int]]] = {}
    for item in items:
        if median_scores is not None and item.item_id in median_scores:
            score = median_scores[item.item_id]
        elif item.expert_ratings:
            score = item.hard_expert_target()
        else:
            continue
        by_score.setdefault(score, []).append((item, score))

    exemplars = []
    exemplar_ids = set()
    for level in range(label_min, label_max + 1):
        candidates = sorted(by_score.get(level, []), key=lambda x: x[0].item_id)
        if not candidates:
            continue
        chosen_item, chosen_score = rng.choice(candidates)
        exemplars.append({"item": chosen_item, "score": chosen_score})
        exemplar_ids.add(chosen_item.item_id)

    remaining = [item for item in items if item.item_id not in exemplar_ids]
    return exemplars, remaining


def assign_splits(items: list[EmotionItem], split_ratio: float, seed: int) -> None:
    """Assign val/test splits in-place with stratification on expert median label.

    Ensures each label is represented proportionally in both val and test splits.
    Falls back to unstratified random split if stratification fails (e.g. single-item labels).
    """
    rng = random.Random(seed)

    # Group indices by hard expert target (median label)
    from collections import defaultdict
    by_label: dict[int, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        try:
            label = item.hard_expert_target()
        except (ValueError, IndexError):
            label = 0  # fallback for items without expert ratings
        by_label[label].append(i)

    val_set: set[int] = set()
    for label, indices in by_label.items():
        rng.shuffle(indices)
        if len(indices) == 1:
            # Single-item label: assign based on split_ratio probability
            val_set.update(indices[:1] if rng.random() < split_ratio else [])
        else:
            n_val = max(1, int(len(indices) * split_ratio))
            # Ensure at least 1 item remains for test
            n_val = min(n_val, len(indices) - 1)
            val_set.update(indices[:n_val])

    for i, item in enumerate(items):
        item.split = "val" if i in val_set else "test"


class DatasetLoader:
    def __init__(
        self,
        emotions_config: Path,
        data_dir: Path = Path("data"),
        split_ratio: float = 0.5,
        seed: int = 42,
    ):
        self.registry = EmotionRegistry.from_yaml(emotions_config)
        self.data_dir = data_dir
        self.split_ratio = split_ratio
        self.seed = seed

    def list_emotions(self) -> list[str]:
        """Return dataset names available for --dataset all (excludes internal fixtures)."""
        return [
            name for name, cfg in self.registry.datasets.items()
            if not cfg.internal
        ]

    def resolve_datasets(self, name: str) -> list[str]:
        """Resolve a --dataset argument to a list of dataset names.

        Accepts: 'all', a group name (e.g. 'emotions'), or a single dataset name.
        """
        if name == "all":
            return self.list_emotions()

        # Check if it's a group name
        group_members = [
            ds_name for ds_name, cfg in self.registry.datasets.items()
            if cfg.group == name and not cfg.internal
        ]
        if group_members:
            return group_members

        # Single dataset name
        return [name]

    def _load_score_map(self, csv_path: Path) -> dict[str, int]:
        """Load a CSV and return {sentence: score} mapping."""
        df = pd.read_csv(csv_path)
        sentences_col = "sentences"
        if sentences_col not in df.columns:
            return {}
        return dict(zip(df[sentences_col].astype(str), df["score"].astype(int)))

    def load_emotion(self, name: str) -> list[EmotionItem]:
        config = self.registry.datasets[name]
        emotion_dir = self.data_dir / name

        # reference.csv is the canonical sentence list
        ref_path = emotion_dir / "reference.csv"
        if not ref_path.exists():
            raise FileNotFoundError(
                f"No reference.csv in {emotion_dir}. "
                f"Run: python -m src.cli.main reference --csv {emotion_dir}/{config.experts[0]}.csv"
            )

        ref_df = pd.read_csv(ref_path)
        sentences = ref_df["sentences"].astype(str).tolist()
        item_ids = ref_df["item_id"].astype(str).tolist()

        # Build items from reference
        items: list[EmotionItem] = []
        for item_id, sentence in zip(item_ids, sentences):
            items.append(EmotionItem(
                item_id=item_id,
                sentence=sentence,
                emotion=name,
                split="",
                label_min=config.label_min,
                label_max=config.label_max,
            ))

        # Load expert scores by sentence match
        for expert_name in config.experts:
            expert_path = emotion_dir / f"{expert_name}.csv"
            if not expert_path.exists():
                continue
            score_map = self._load_score_map(expert_path)
            for item in items:
                score = score_map.get(item.sentence)
                if score is not None:
                    item.expert_ratings[expert_name] = score

        # Load crowd scores (same pattern as experts)
        for crowd_name in config.crowd_raters:
            crowd_path = emotion_dir / f"{crowd_name}.csv"
            if not crowd_path.exists():
                continue
            score_map = self._load_score_map(crowd_path)
            for item in items:
                score = score_map.get(item.sentence)
                if score is not None:
                    item.crowd_ratings[crowd_name] = score

        # Assign splits
        assign_splits(items, self.split_ratio, self.seed)

        return items

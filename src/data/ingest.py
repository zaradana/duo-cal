# src/data/ingest.py
"""Download external datasets from HuggingFace and convert to project CSV format."""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from src.core.logger import get_logger
from src.data.schemas import EmotionConfig

logger = get_logger(__name__)


def _map_label(source: str, raw_label: int | float) -> int:
    """Convert raw dataset label to ordinal score."""
    if source == "yelp":
        return int(raw_label) + 1
    elif source == "amazon":
        return int(raw_label) + 1
    elif source == "onestop":
        return 3 - int(raw_label)
    else:
        raise ValueError(f"Unknown source: {source!r}")


def _sample_balanced(
    texts: list[str],
    labels: list[int],
    n: int,
    seed: int,
) -> tuple[list[str], list[int]]:
    """Sample n items balanced across unique label values.

    No duplicates. Deterministic from seed. Returns all if n > len(texts).
    """
    if n >= len(texts):
        return texts[:], labels[:]

    rng = random.Random(seed)
    indices = list(range(len(texts)))
    rng.shuffle(indices)

    # Group shuffled indices by label
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx in indices:
        by_label[labels[idx]].append(idx)

    k = len(by_label)
    per_label = n // k
    remainder = n - k * per_label

    selected: set[int] = set()
    selected_ordered: list[int] = []

    # Take per_label items from each label group
    for label in sorted(by_label.keys()):
        for idx in by_label[label][:per_label]:
            selected.add(idx)
            selected_ordered.append(idx)

    # Take remainder from the pool of unselected items (in shuffled order)
    for idx in indices:
        if len(selected_ordered) >= n:
            break
        if idx not in selected:
            selected.add(idx)
            selected_ordered.append(idx)

    return (
        [texts[i] for i in selected_ordered],
        [labels[i] for i in selected_ordered],
    )


def _write_csvs(
    items: list[dict],
    output_dir: Path,
) -> None:
    """Write reference.csv and expert1.csv to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "reference.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "sentences"])
        writer.writeheader()
        for item in items:
            writer.writerow({"item_id": item["item_id"], "sentences": item["sentences"]})

    with open(output_dir / "expert1.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "sentences", "score"])
        writer.writeheader()
        for item in items:
            writer.writerow({
                "item_id": item["item_id"],
                "sentences": item["sentences"],
                "score": item["score"],
            })


# ---------------------------------------------------------------------------
# ASAP helpers
# ---------------------------------------------------------------------------

# Per-rater score ranges (NOT domain1_score, which is summed for sets 1 & 7)
_ASAP_SCALE: dict[int, tuple[int, int]] = {
    1: (1, 6),  2: (1, 6), 3: (0, 3), 4: (0, 3),
    5: (0, 4),  6: (0, 4), 7: (0, 15), 8: (0, 60),
}


def _normalize_asap_score(raw: int, raw_min: int) -> int:
    """Normalize ASAP score: shift so minimum becomes 1."""
    return raw - raw_min + 1


def _load_asap(tsv_path: Path, essay_set: int) -> tuple[list[str], list[int], list[int]]:
    """Load ASAP TSV, filter by essay_set, return (texts, rater1_scores, rater2_scores).

    Raises FileNotFoundError with instructions if tsv_path doesn't exist.
    Normalizes scores using _normalize_asap_score.
    """
    if not tsv_path.exists():
        raise FileNotFoundError(
            f"ASAP TSV not found at {tsv_path}. "
            "Download the dataset from Kaggle: "
            "https://www.kaggle.com/competitions/asap-aes/data"
        )

    raw_min = _ASAP_SCALE[essay_set][0]

    texts: list[str] = []
    rater1_scores: list[int] = []
    rater2_scores: list[int] = []

    with open(tsv_path, newline="", encoding="latin-1") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        # Locate required column indices
        idx_set = header.index("essay_set")
        idx_essay = header.index("essay")
        idx_r1 = header.index("rater1_domain1")
        idx_r2 = header.index("rater2_domain1")

        for row in reader:
            if int(row[idx_set]) != essay_set:
                continue
            texts.append(row[idx_essay])
            rater1_scores.append(_normalize_asap_score(int(row[idx_r1]), raw_min))
            rater2_scores.append(_normalize_asap_score(int(row[idx_r2]), raw_min))

    return texts, rater1_scores, rater2_scores


# ---------------------------------------------------------------------------
# Multi-rater CSV writing
# ---------------------------------------------------------------------------

def _write_multi_rater_csvs(items: list[dict], output_dir: Path) -> None:
    """Write reference.csv and per-rater CSVs to output_dir.

    Each item dict has: item_id, sentences, and one key per rater name
    (e.g. rater1, rater2) with the score.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Detect rater names from keys (everything except item_id and sentences)
    reserved = {"item_id", "sentences"}
    if items:
        rater_names = [k for k in items[0] if k not in reserved]
    else:
        rater_names = []

    with open(output_dir / "reference.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "sentences"])
        writer.writeheader()
        for item in items:
            writer.writerow({"item_id": item["item_id"], "sentences": item["sentences"]})

    for rater in rater_names:
        with open(output_dir / f"{rater}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["item_id", "sentences", "score"])
            writer.writeheader()
            for item in items:
                writer.writerow({
                    "item_id": item["item_id"],
                    "sentences": item["sentences"],
                    "score": item[rater],
                })


# ---------------------------------------------------------------------------
# Civil Comments helpers
# ---------------------------------------------------------------------------

def _bin_toxicity(toxicity: float) -> int:
    """Convert toxicity float (0.0-1.0) to ordinal bin (1-5).

    5-category equal-width bins. toxicity == 0.0 maps to 1.
    score = ceil(toxicity * 5) clamped to [1, 5].
    """
    if toxicity == 0.0:
        return 1
    return max(1, min(5, math.ceil(toxicity * 5)))


def _download_civil_comments(n_per_bin: int, seed: int) -> tuple[list[str], list[int]]:
    """Stream from HuggingFace with per-bin buffers. Returns (texts, scores).

    Stop each buffer at n_per_bin items. Continue streaming for unfilled bins
    up to a max-rows cap (~500K). Warn if any bin is underfilled.
    """
    from datasets import load_dataset

    max_rows = 500_000
    buffers: dict[int, list[tuple[str, int]]] = {b: [] for b in range(1, 6)}

    ds = load_dataset("google/civil_comments", split="train", streaming=True)
    rows_seen = 0

    for row in ds:
        if rows_seen >= max_rows:
            break
        rows_seen += 1

        bin_ = _bin_toxicity(float(row["toxicity"]))
        if len(buffers[bin_]) < n_per_bin:
            buffers[bin_].append((row["text"], bin_))

        if all(len(buffers[b]) >= n_per_bin for b in range(1, 6)):
            break

    for b in range(1, 6):
        if len(buffers[b]) < n_per_bin:
            logger.warning(
                "Civil Comments bin %d underfilled: got %d / %d items",
                b, len(buffers[b]), n_per_bin,
            )

    all_items = [item for b in range(1, 6) for item in buffers[b]]
    rng = random.Random(seed)
    rng.shuffle(all_items)

    texts = [t for t, _ in all_items]
    scores = [s for _, s in all_items]
    return texts, scores


def _load_lewidi(
    data_dir: Path,
    dataset_name: str,
    sample_size: int | None,
    seed: int,
    label_min: int,
    label_max: int,
    text_formatter,
) -> tuple[list[dict], dict]:
    """Load a LeWiDi dataset (CSC, Paraphrase, etc.).

    Returns (items, annotations_data) where each item has item_id, sentences, score (median).
    annotations_data has per-annotator ratings and soft labels.
    """
    import statistics

    lewidi_dir = data_dir / "lewidi_raw" / "LeWiDi_3-2025" / dataset_name
    if not lewidi_dir.exists():
        raise FileNotFoundError(
            f"LeWiDi {dataset_name} data not found at {lewidi_dir}. "
            "Run: git clone https://github.com/Le-Wi-Di/le-wi-di.github.io.git data/lewidi_raw"
        )

    # Load all splits
    all_data = {}
    for split in ["train", "dev", "test"]:
        path = lewidi_dir / f"{dataset_name}_{split}.json"
        if path.exists():
            with open(path) as f:
                all_data.update(json.load(f))

    # Build items with median score
    items = []
    annotations_data = {}
    for orig_id, entry in all_data.items():
        text = text_formatter(entry)
        ratings = [int(v) for v in entry["annotations"].values()]
        # Clamp to label range
        ratings = [max(label_min, min(label_max, r)) for r in ratings]
        median_score = int(statistics.median(ratings))

        items.append({
            "item_id": f"item_{len(items)+1:04d}",
            "sentences": text,
            "score": median_score,
        })
        annotations_data[items[-1]["item_id"]] = {
            "ratings": {k: int(v) for k, v in entry["annotations"].items()},
            "soft_label": entry.get("soft_label", {}),
            "n_annotators": entry.get("number of annotators", len(ratings)),
        }

    # Sample if requested
    if sample_size is not None and sample_size < len(items):
        item_texts = [it["sentences"] for it in items]
        item_labels = [it["score"] for it in items]
        sampled_texts, _ = _sample_balanced(item_texts, item_labels, sample_size, seed)
        text_to_indices: dict[str, list[int]] = {}
        for idx, text in enumerate(item_texts):
            text_to_indices.setdefault(text, []).append(idx)
        sampled_indices: set[int] = set()
        for text in sampled_texts:
            candidates = [i for i in text_to_indices[text] if i not in sampled_indices]
            if candidates:
                sampled_indices.add(candidates[0])
        old_ids = [items[i]["item_id"] for i in sorted(sampled_indices)]
        items = [items[i] for i in sorted(sampled_indices)]
        new_annotations = {}
        for i, item in enumerate(items):
            old_id = item["item_id"]
            new_id = f"item_{i+1:04d}"
            item["item_id"] = new_id
            new_annotations[new_id] = annotations_data[old_id]
        annotations_data = new_annotations

    return items, annotations_data


def _load_csc(data_dir: Path, sample_size: int | None, seed: int) -> tuple[list[dict], dict]:
    """Load LeWiDi CSC (Conversational Sarcasm Corpus)."""
    def fmt(entry):
        return f"Context: {entry['text']['context']}\nResponse: {entry['text']['response']}"
    return _load_lewidi(data_dir, "CSC", sample_size, seed, 1, 6, fmt)


def _load_paraphrase(data_dir: Path, sample_size: int | None, seed: int) -> tuple[list[dict], dict]:
    """Load LeWiDi Paraphrase dataset. Scale -5 to +5, shifted to 1-11."""
    def fmt(entry):
        return f"Question 1: {entry['text']['Question1']}\nQuestion 2: {entry['text']['Question2']}"
    items, annotations = _load_lewidi(data_dir, "Paraphrase", sample_size, seed, -5, 5, fmt)
    # Shift scores from -5..+5 to 1..11
    for item in items:
        item["score"] = item["score"] + 6  # -5→1, 0→6, +5→11
    for ann_data in annotations.values():
        ann_data["ratings"] = {k: int(v) + 6 for k, v in ann_data["ratings"].items()}
        ann_data["soft_label"] = {str(int(k) + 6): v for k, v in ann_data["soft_label"].items()}
    return items, annotations


def _write_lewidi_csvs(items: list[dict], annotations_data: dict, output_dir: Path, max_raters: int) -> list[str]:
    """Write reference.csv, per-rater CSVs, and median.csv for LeWiDi datasets.

    Each item's annotators are written as positional raters (rater1, rater2, ...).
    Items with fewer annotators than max_raters are skipped for those rater files.
    Returns list of rater names written.
    """
    import statistics

    output_dir.mkdir(parents=True, exist_ok=True)

    # reference.csv
    with open(output_dir / "reference.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "sentences"])
        writer.writeheader()
        for item in items:
            writer.writerow({"item_id": item["item_id"], "sentences": item["sentences"]})

    # Build per-rater data (positional: rater1 = first annotator, etc.)
    rater_data: dict[str, list[dict]] = {f"rater{i+1}": [] for i in range(max_raters)}
    for item in items:
        ann_data = annotations_data.get(item["item_id"], {})
        ratings = ann_data.get("ratings", {})
        rater_ids = sorted(ratings.keys())
        for i in range(max_raters):
            if i < len(rater_ids):
                rater_data[f"rater{i+1}"].append({
                    "item_id": item["item_id"],
                    "sentences": item["sentences"],
                    "score": ratings[rater_ids[i]],
                })

    # Write per-rater CSVs
    rater_names = []
    for rater_name, rows in rater_data.items():
        if not rows:
            continue
        rater_names.append(rater_name)
        with open(output_dir / f"{rater_name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["item_id", "sentences", "score"])
            writer.writeheader()
            writer.writerows(rows)

    # median.csv
    with open(output_dir / "median.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "sentences", "median_score"])
        writer.writeheader()
        for item in items:
            writer.writerow({
                "item_id": item["item_id"],
                "sentences": item["sentences"],
                "median_score": item["score"],
            })

    return rater_names


def _download_imdb() -> tuple[list[str], list[int]]:
    """Load Daksh0505/IMDB-Reviews (1-10 ratings), return (texts, scores).

    Dataset is nested JSON: each row is a movie with a list of review objects.
    Uses huggingface_hub to download the raw JSON files directly.
    """
    from huggingface_hub import HfApi, hf_hub_download
    import json as _json

    api = HfApi()
    files = api.list_repo_files("Daksh0505/IMDB-Reviews", repo_type="dataset")
    json_files = [f for f in files if f.endswith("_reviews.json")]

    texts = []
    scores = []
    for jf in json_files:
        path = hf_hub_download("Daksh0505/IMDB-Reviews", jf, repo_type="dataset")
        with open(path) as f:
            data = _json.load(f)
        reviews = data if isinstance(data, list) else data.get("reviews", [])
        for rev in reviews:
            review_text = rev.get("review", "")
            rating = rev.get("rating")
            if not review_text.strip() or rating is None:
                continue
            try:
                score = int(rating)
            except (ValueError, TypeError):
                continue
            if 1 <= score <= 10:
                texts.append(review_text)
                scores.append(score)

    logger.info(f"IMDB: loaded {len(texts)} reviews from {len(json_files)} movie files")
    return texts, scores


def _download_yelp() -> tuple[list[str], list[int]]:
    """Load Yelp Review Full, return (texts, raw_labels)."""
    from datasets import load_dataset, concatenate_datasets
    ds = load_dataset("Yelp/yelp_review_full")
    combined = concatenate_datasets([ds["train"], ds["test"]])
    return combined["text"], combined["label"]


def _download_amazon() -> tuple[list[str], list[int]]:
    """Load Amazon Reviews (SetFit/amazon_reviews_multi_en), return (texts, raw_labels).

    Uses SetFit's curated English subset (210K reviews, Parquet format).
    Labels are 0–4, same mapping as Yelp (score = label + 1).
    """
    from datasets import load_dataset, concatenate_datasets
    ds = load_dataset("SetFit/amazon_reviews_multi_en")
    combined = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])
    return combined["text"], combined["label"]


def _download_onestop() -> tuple[list[str], list[int]]:
    """Load OneStopEnglish QA dataset, return (texts, raw_labels)."""
    from datasets import load_dataset
    ds = load_dataset("malmaud/onestop_qa", split="train")
    return ds["paragraph"], ds["level"]


def ingest_dataset(
    emotion_name: str,
    config: EmotionConfig,
    data_dir: Path,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Download, sample, and write CSVs for an emotion. Returns the output directory."""
    if config.source is None:
        raise ValueError(
            f"Emotion {emotion_name!r} has no source field — "
            "cannot ingest. Set source in datasets.yaml."
        )

    output_dir = data_dir / emotion_name
    ref_path = output_dir / "reference.csv"
    if ref_path.exists() and not force:
        return output_dir

    # --- LeWiDi datasets (CSC, Paraphrase) ---
    if config.source in ("csc", "paraphrase"):
        if config.source == "csc":
            items, annotations_data = _load_csc(data_dir, config.sample_size, seed)
            max_raters = 6
        else:
            items, annotations_data = _load_paraphrase(data_dir, config.sample_size, seed)
            max_raters = 4
        rater_names = _write_lewidi_csvs(items, annotations_data, output_dir, max_raters)
        # Also save raw annotations for reference
        annotations_path = output_dir / "annotations.json"
        with open(annotations_path, "w") as f:
            json.dump(annotations_data, f, indent=2)
        logger.info(f"Wrote {len(rater_names)} rater CSVs + median.csv ({len(items)} items)")
        return output_dir

    # --- ASAP (multi-rater) ---
    if config.source == "asap":
        if config.source_path is None:
            raise ValueError(
                f"Emotion {emotion_name!r} with source='asap' requires source_path. "
                "Set source_path in datasets.yaml to the local TSV file path."
            )
        # Extract essay set number from emotion name (e.g. "asap_set3" → 3)
        try:
            essay_set = int(emotion_name.rsplit("_set", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f"Cannot parse essay set from emotion name {emotion_name!r}. "
                "Expected format: asap_set<N> (e.g. asap_set3)."
            ) from exc

        texts, rater1_scores, rater2_scores = _load_asap(Path(config.source_path), essay_set)

        # Build multi-rater items
        items = []
        for i, (text, r1, r2) in enumerate(zip(texts, rater1_scores, rater2_scores), start=1):
            items.append({
                "item_id": f"item_{i:04d}",
                "sentences": text,
                "rater1": r1,
                "rater2": r2,
            })

        # Sample if requested (balanced by rater1 scores)
        if config.sample_size is not None:
            item_texts = [it["sentences"] for it in items]
            item_labels = [it["rater1"] for it in items]
            sampled_texts, _ = _sample_balanced(item_texts, item_labels, config.sample_size, seed)
            # Index-based filtering to handle duplicate essay texts correctly
            text_to_indices: dict[str, list[int]] = {}
            for idx, text in enumerate(item_texts):
                text_to_indices.setdefault(text, []).append(idx)
            sampled_indices: set[int] = set()
            for text in sampled_texts:
                candidates = [i for i in text_to_indices[text] if i not in sampled_indices]
                if candidates:
                    sampled_indices.add(candidates[0])
            items = [items[i] for i in sorted(sampled_indices)]

        _write_multi_rater_csvs(items, output_dir)
        return output_dir

    # --- Civil Comments ---
    if config.source == "civil_comments":
        n_per_bin = (config.sample_size // 5) if config.sample_size else 100
        texts, scores = _download_civil_comments(n_per_bin, seed)

        items = []
        for i, (text, score) in enumerate(zip(texts, scores), start=1):
            items.append({
                "item_id": f"item_{i:04d}",
                "sentences": text,
                "score": score,
            })

        _write_csvs(items, output_dir)
        return output_dir

    # --- IMDB (already 1-10, no mapping needed) ---
    if config.source == "imdb":
        texts, mapped_labels = _download_imdb()

        if config.sample_size is not None:
            texts, mapped_labels = _sample_balanced(texts, mapped_labels, config.sample_size, seed)

        items = []
        for i, (text, score) in enumerate(zip(texts, mapped_labels), start=1):
            items.append({
                "item_id": f"item_{i:04d}",
                "sentences": text,
                "score": score,
            })

        _write_csvs(items, output_dir)
        return output_dir

    # --- HuggingFace sources ---
    if config.source == "yelp":
        texts, raw_labels = _download_yelp()
    elif config.source == "amazon":
        texts, raw_labels = _download_amazon()
    elif config.source == "onestop":
        texts, raw_labels = _download_onestop()
    else:
        raise ValueError(f"Unknown source: {config.source!r}")

    # Map labels
    mapped_labels = [_map_label(config.source, lbl) for lbl in raw_labels]

    # Sample
    if config.sample_size is not None:
        texts, mapped_labels = _sample_balanced(texts, mapped_labels, config.sample_size, seed)

    # Build items
    items = []
    for i, (text, score) in enumerate(zip(texts, mapped_labels), start=1):
        items.append({
            "item_id": f"item_{i:04d}",
            "sentences": text,
            "score": score,
        })

    _write_csvs(items, output_dir)
    return output_dir

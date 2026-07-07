"""Generate Croissant JSON-LD metadata for NeurIPS dataset submission."""
from __future__ import annotations

import json
from datetime import date
from typing import Any

from src.data.schemas import SubmissionConfig


_CROISSANT_CONTEXT = {
    "@vocab": "https://schema.org/",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "sc": "https://schema.org/",
    "dct": "http://purl.org/dc/terms/",
}

_EXPERT_FIELDS = [
    {"@type": "cr:Field", "name": "item_id", "dataType": "sc:Text"},
    {"@type": "cr:Field", "name": "sentences", "dataType": "sc:Text"},
    {"@type": "cr:Field", "name": "score", "dataType": "sc:Integer"},
]

_MEDIAN_FIELDS = [
    {"@type": "cr:Field", "name": "item_id", "dataType": "sc:Text"},
    {"@type": "cr:Field", "name": "sentences", "dataType": "sc:Text"},
    {"@type": "cr:Field", "name": "median_score", "dataType": "sc:Integer"},
]


def generate_croissant(config: SubmissionConfig, emotions: list[str]) -> dict[str, Any]:
    """Generate a Croissant 1.0 JSON-LD document for the emotions dataset."""
    repo_url = f"https://huggingface.co/datasets/{config.repo}"

    record_sets = []
    for emotion in emotions:
        record_sets.append({
            "@type": "cr:RecordSet",
            "name": f"{emotion}_expert",
            "description": f"Expert annotations for {emotion}",
            "field": _EXPERT_FIELDS,
        })
        record_sets.append({
            "@type": "cr:RecordSet",
            "name": f"{emotion}_median",
            "description": f"Median expert annotation for {emotion}",
            "field": _MEDIAN_FIELDS,
        })

    return {
        "@context": _CROISSANT_CONTEXT,
        "@type": "sc:Dataset",
        "name": config.metadata.name,
        "description": config.metadata.description,
        "url": repo_url,
        "license": config.license,
        "inLanguage": config.metadata.language,
        "datePublished": str(date.today()),
        "cr:recordSet": record_sets,
        # RAI extension fields — all rai: namespace
        "rai:personalSensitiveInformation": "No",
        "rai:dataCollection": config.rai.data_collection,
        "rai:dataBiases": config.rai.known_biases,
        "rai:annotatorDemographics": config.rai.annotator_demographics,
        "rai:dataUseCases": (
            f"Intended: {config.rai.intended_uses.strip()}\n"
            f"Prohibited: {config.rai.prohibited_uses.strip()}"
        ),
        "rai:dataReleaseMaintenancePlan": config.rai.maintenance,
    }


def to_json(doc: dict[str, Any]) -> str:
    """Serialize a Croissant document to indented JSON."""
    return json.dumps(doc, indent=2, ensure_ascii=False)

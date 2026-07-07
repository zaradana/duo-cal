from __future__ import annotations

import numpy as np


def label_logprobs_to_logits(
    label_logprobs: dict[int, float],
    label_min: int,
    label_k: int,
    missing_logit: float = -100.0,
) -> np.ndarray:
    """Convert a label_logprobs dict to a (K,) logit array with sentinel fill."""
    logits = np.full(label_k, missing_logit)
    for label, lp in label_logprobs.items():
        idx = label - label_min
        if 0 <= idx < label_k:
            logits[idx] = lp
    return logits

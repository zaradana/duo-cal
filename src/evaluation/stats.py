"""Reusable statistical helpers: softmax."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Softmax
# ---------------------------------------------------------------------------

def softmax(logits: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Temperature-scaled softmax. logits: (n, K) or (K,)."""
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    scaled = logits / tau
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)

from __future__ import annotations

from src.inference.prompts import parse_label


def extract_label_logprobs(
    choice_logprobs,
    label_space: list[int],
) -> dict[int, float] | None:
    """Extract label logprobs from an OpenAI-compatible choice.logprobs object."""
    if not choice_logprobs or not choice_logprobs.content:
        return None
    label_logprobs: dict[int, float] = {}
    for token_info in choice_logprobs.content:
        for top in token_info.top_logprobs:
            lbl = parse_label(top.token, label_space)
            if lbl is not None and lbl not in label_logprobs:
                label_logprobs[lbl] = top.logprob
    return label_logprobs if label_logprobs else None

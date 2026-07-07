from __future__ import annotations

import re


def parse_label(raw_text: str, label_space: list[int]) -> int | None:
    text = raw_text.strip()
    label_strs = {str(k) for k in label_space}

    # Try exact match first
    if text in label_strs:
        return int(text)

    # Extract all numbers from text
    found = re.findall(r"\b(\d+)\b", text)
    valid = [int(n) for n in found if n in label_strs]

    if len(valid) == 1:
        return valid[0]

    # Ambiguous or no match
    return None


def render_strict_reprompt(label_space: list[int]) -> str:
    label_str = ", ".join(str(k) for k in label_space)
    return (
        f"Your previous response was not a valid label. "
        f"Return exactly one number from this set: {label_str}\n"
        f"Reply with only the number, nothing else."
    )

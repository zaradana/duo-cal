"""End-to-end integration tests for few-shot learning."""
import tempfile
from pathlib import Path

from src.data.dataset import EmotionItem, assign_splits, select_exemplars
from src.data.cache import InferenceCache
from src.inference.inference import InferenceOrchestrator


def test_few_shot_exemplar_selection_and_prompt_rendering():
    """End-to-end: exemplar selection → split assignment → prompt rendering."""

    # Create items with scores 1-10
    items = []
    for i in range(100):
        score = (i % 10) + 1
        items.append(EmotionItem(
            item_id=f"item_{i:03d}", sentence=f"sentence about level {score}",
            emotion="sadness", split="",
            expert_ratings={"e1": score, "e2": score},
        ))

    # Select exemplars
    exemplars, remaining = select_exemplars(items, label_min=1, label_max=10, seed=42)
    assert len(exemplars) == 10
    assert len(remaining) == 90

    # Assign splits on remaining
    assign_splits(remaining, split_ratio=0.5, seed=42)
    n_val = sum(1 for it in remaining if it.split == "val")
    n_test = sum(1 for it in remaining if it.split == "test")
    assert n_val + n_test == 90
    assert n_val >= 40  # stratified split: at least 1 per label in val
    assert n_test >= 40

    # Exemplars should not be in val or test
    exemplar_ids = {e["item"].item_id for e in exemplars}
    for item in remaining:
        assert item.item_id not in exemplar_ids

    # Build few-shot examples
    few_shot_examples = [
        {"sentence": e["item"].sentence, "score": e["score"]}
        for e in exemplars
    ]

    # Create a temp prompt template with {{examples}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Rate {{emotion}}.\n{{examples}}\nText: {{sentence}}\nReturn one number from {{label_set}}")
        template_path = Path(f.name)

    try:
        # Zero-shot: no examples in prompt
        orch_zero = InferenceOrchestrator(
            cache=InferenceCache(),
            prompt_template_path=template_path,
        )
        prompt_zero = orch_zero._render_prompt(remaining[0])
        assert "Examples:" not in prompt_zero
        assert remaining[0].sentence in prompt_zero

        # Few-shot: examples in prompt
        orch_few = InferenceOrchestrator(
            cache=InferenceCache(),
            prompt_template_path=template_path,
            few_shot_examples=few_shot_examples,
        )
        prompt_few = orch_few._render_prompt(remaining[0])
        assert "Examples:" in prompt_few
        assert remaining[0].sentence in prompt_few
        # All 10 exemplar sentences should be in the prompt
        for ex in few_shot_examples:
            assert ex["sentence"] in prompt_few
            assert f"Score: {ex['score']}" in prompt_few

        # Different prompt versions (for cache isolation)
        assert orch_zero.prompt_version != orch_few.prompt_version
    finally:
        template_path.unlink(missing_ok=True)

def test_parse_label_valid():
    from src.inference.prompts import parse_label
    assert parse_label("5", label_space=list(range(1, 11))) == 5
    assert parse_label("  7\n", label_space=list(range(1, 11))) == 7
    assert parse_label("The answer is 3.", label_space=list(range(1, 11))) == 3

def test_parse_label_invalid():
    from src.inference.prompts import parse_label
    assert parse_label("eleven", label_space=list(range(1, 11))) is None
    assert parse_label("", label_space=list(range(1, 11))) is None

def test_parse_label_rejects_multiple():
    from src.inference.prompts import parse_label
    # If multiple valid labels appear, reject as ambiguous
    assert parse_label("3 and 7", label_space=list(range(1, 11))) is None

def test_render_strict_reprompt():
    from src.inference.prompts import render_strict_reprompt
    text = render_strict_reprompt(label_space=list(range(1, 11)))
    assert "one number" in text.lower() or "exactly one" in text.lower()

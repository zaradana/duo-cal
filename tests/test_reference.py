# tests/test_reference.py
import pandas as pd
import pytest


@pytest.fixture
def emotion_dir(tmp_path):
    d = tmp_path / "sadness"
    d.mkdir()
    df = pd.DataFrame({
        "sentences": ["I feel sad", "Life is hard", "Nothing matters"],
        "score": [7, 8, 9],
    })
    df.to_csv(d / "expert1.csv", index=False)
    return d


def test_create_reference(emotion_dir):
    from src.data.reference import create_reference

    ref_path = create_reference(emotion_dir / "expert1.csv")
    assert ref_path.exists()

    ref = pd.read_csv(ref_path)
    assert list(ref.columns) == ["item_id", "sentences"]
    assert len(ref) == 3
    assert ref["item_id"].tolist() == ["item_001", "item_002", "item_003"]
    assert ref["sentences"].tolist() == ["I feel sad", "Life is hard", "Nothing matters"]


def test_create_reference_skips_if_exists(emotion_dir):
    from src.data.reference import create_reference

    create_reference(emotion_dir / "expert1.csv")
    # Second call should not overwrite
    ref_path = create_reference(emotion_dir / "expert1.csv")
    assert ref_path.exists()


def test_load_reference(emotion_dir):
    from src.data.reference import create_reference, load_reference

    create_reference(emotion_dir / "expert1.csv")
    ref_map = load_reference(emotion_dir)
    assert ref_map["I feel sad"] == "item_001"
    assert ref_map["Nothing matters"] == "item_003"


def test_load_reference_missing(tmp_path):
    from src.data.reference import load_reference

    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path)


def test_apply_reference(emotion_dir):
    from src.data.reference import apply_reference, create_reference

    # Add a second expert file
    df2 = pd.DataFrame({
        "sentences": ["I feel sad", "Life is hard", "Nothing matters"],
        "score": [6, 7, 8],
    })
    df2.to_csv(emotion_dir / "expert2.csv", index=False)

    create_reference(emotion_dir / "expert1.csv")
    apply_reference(emotion_dir / "expert2.csv")

    result = pd.read_csv(emotion_dir / "expert2.csv")
    assert "item_id" in result.columns
    assert result["item_id"].tolist() == ["item_001", "item_002", "item_003"]


def test_apply_reference_partial_match(emotion_dir):
    from src.data.reference import apply_reference, create_reference

    df2 = pd.DataFrame({
        "sentences": ["I feel sad", "Unknown sentence"],
        "score": [6, 5],
    })
    df2.to_csv(emotion_dir / "other.csv", index=False)

    create_reference(emotion_dir / "expert1.csv")
    apply_reference(emotion_dir / "other.csv")

    result = pd.read_csv(emotion_dir / "other.csv")
    assert result["item_id"].tolist()[0] == "item_001"
    assert pd.isna(result["item_id"].tolist()[1])

# tests/test_decoding.py
import math
import numpy as np


def test_logprobs_to_distribution():
    from src.evaluation.decoding import logprobs_to_distribution
    logprobs = {1: -2.0, 5: -0.5, 10: -1.5}
    dist = logprobs_to_distribution(logprobs, label_min=1, label_max=10)
    assert len(dist) == 10
    assert abs(sum(dist) - 1.0) < 1e-6
    assert dist[4] > dist[0]  # label 5 had highest logprob


def test_median_decoder():
    from src.evaluation.decoding import decode_median
    # All mass on label 5 (index 4)
    dist = [0.0] * 10
    dist[4] = 1.0
    assert decode_median(dist, label_min=1) == 5


def test_median_decoder_spread():
    from src.evaluation.decoding import decode_median
    # 0.3 on label 4, 0.3 on label 5, 0.4 on label 6
    dist = [0.0] * 10
    dist[3] = 0.3
    dist[4] = 0.3
    dist[5] = 0.4
    assert decode_median(dist, label_min=1) == 5  # cumulative >= 0.5 at k=5


def test_mode_decoder():
    from src.evaluation.decoding import decode_mode
    dist = [0.0] * 10
    dist[6] = 0.5
    dist[3] = 0.3
    assert decode_mode(dist, label_min=1) == 7  # index 6 → label 7


def test_expected_decoder():
    from src.evaluation.decoding import decode_expected
    dist = [0.0] * 10
    dist[4] = 1.0  # all mass on label 5
    assert abs(decode_expected(dist, label_min=1) - 5.0) < 1e-6


def test_confidence_outputs():
    from src.evaluation.decoding import compute_confidence
    dist = [0.0] * 10
    dist[3] = 0.2   # label 4
    dist[4] = 0.6   # label 5
    dist[5] = 0.2   # label 6
    conf = compute_confidence(dist, label_min=1)
    assert conf["pred_median"] == 5
    assert conf["pred_mode"] == 5
    assert abs(conf["pred_expected"] - 5.0) < 1e-6
    assert conf["top_prob"] == 0.6
    assert abs(conf["within_1_prob"] - 1.0) < 1e-6  # all within ±1 of 5
    assert conf["ordinal_variance"] < 1.0  # tight distribution


def test_central_interval():
    from src.evaluation.decoding import compute_confidence
    # Spread distribution
    dist = [0.1] * 10
    conf = compute_confidence(dist, label_min=1)
    lo, hi = conf["central_interval_80"]
    assert lo >= 1
    assert hi <= 10
    assert lo < hi

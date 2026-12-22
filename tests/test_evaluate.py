"""Metrics and code-only checks used in the evaluation (src/evaluate.py). No LLM calls."""
import math

import pytest

from src.evaluate import ANSWER_CHECKS, SHOULD_DECLINE, _kappa, checks_for, price_checks, rank_metrics, rank_of, wer


def test_rank_of():
    assert rank_of(["a", "b", "c"], "b") == 2
    assert rank_of(["a", "b", "c"], "z") is None


def test_rank_metrics_perfect_and_empty():
    assert rank_metrics([1, 1]) == {"R@1": 1.0, "R@5": 1.0, "R@10": 1.0, "MRR@10": 1.0, "nDCG@10": 1.0}
    assert rank_metrics([None, None]) == {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0, "MRR@10": 0.0, "nDCG@10": 0.0}


def test_rank_metrics_mixed():
    m = rank_metrics([1, 3, 12, None])      # rank 12 is outside the top 10, so it counts as a miss
    assert m["R@1"] == 0.25
    assert m["R@5"] == 0.5
    assert m["R@10"] == 0.5
    assert m["MRR@10"] == pytest.approx((1 + 1 / 3) / 4)
    assert m["nDCG@10"] == pytest.approx((1 + 1 / math.log2(4)) / 4)


def test_price_checks_flags_invented_prices():
    context = "[1] Product: Kite\nPrice: $19.99"
    ok = price_checks("**[1] Kite** ($19.99): a kite.", context, "Any kites under $25?", {"max_price": 25})
    assert ok == {"prices_ok": True, "bad_prices": [], "out_of_range": []}

    bad = price_checks("**[1] Kite** ($17.99): a kite.", context, "Any kites?")
    assert bad["prices_ok"] is False and bad["bad_prices"] == [17.99]


def test_price_checks_out_of_range():
    context = "[1] Product: Drone\nPrice: $80.00"
    res = price_checks("**[1] Drone** ($80.00)", context, "Drones under $50?", {"max_price": 50})
    assert res["prices_ok"] is True and res["out_of_range"] == [80.0]


def test_checks_for_decline_types_skip_answer_checks():
    for qtype in SHOULD_DECLINE:
        assert not set(ANSWER_CHECKS) & set(checks_for(qtype))
    assert set(ANSWER_CHECKS) <= set(checks_for("detail"))


def test_kappa():
    assert _kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert _kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0


def test_wer():
    assert wer("a kite under $50", "a kite under 50 dollars") == 0.0   # "$50" and "50 dollars" match
    assert wer("show me kites", "show me bikes") == pytest.approx(1 / 3)
    assert wer("", "") == 0.0

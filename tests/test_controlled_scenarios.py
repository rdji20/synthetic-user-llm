"""Checks for experiment 5's controlled scenarios (evaluation/controlled_scenarios.py)."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import controlled_scenarios as cs  # noqa: E402

SCENARIOS = ROOT / "evaluation/scenarios/controlled_v1.json"


def test_scenario_file_is_complete():
    scenarios = cs.load_scenarios(SCENARIOS)
    assert len(scenarios) == 24
    assert len({s["id"] for s in scenarios}) == 24
    for s in scenarios:
        assert s["user"].strip() and s["assistant"].strip() and len(s["meanings"]) == 2
        replies = [s["replies"][t] for t in cs.TYPES]
        assert all(r.strip() for r in replies)
        assert len(set(replies)) == 4, s["id"]  # four different replies


def test_missing_reply_type_is_rejected(tmp_path):
    bad = {"scenarios": [{"id": "x", "meanings": ["a", "b"], "user": "u", "assistant": "a",
                          "replies": {"expected": "e", "misunderstood": "m", "topic_change": "t"}}]}
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="wrong_assumption"):
        cs.load_scenarios(p)


def test_context_is_request_then_answer():
    s = cs.load_scenarios(SCENARIOS)[0]
    ctx = cs.context(s)
    assert [m["role"] for m in ctx] == ["user", "assistant"]
    assert ctx[0]["content"] == s["user"] and ctx[1]["content"] == s["assistant"]


def _fake(surprises: dict, discrepancy: float = 0.5) -> dict:
    return {"guess": {"opened": True, "stopped_after_close": True}, "samples": [],
            "replies": {t: {"surprise": v, "discrepancy_greedy": discrepancy} for t, v in surprises.items()}}


def test_summary_pairs_and_averages():
    results = [
        _fake({"expected": 1.0, "misunderstood": 4.0, "topic_change": 3.0, "wrong_assumption": 2.0}),
        _fake({"expected": 2.0, "misunderstood": 3.0, "topic_change": 4.0, "wrong_assumption": 2.0}),
    ]
    s = cs.summarize(results)
    assert s["n_scenarios"] == 2
    assert s["by_type"]["expected"]["surprise"] == 1.5
    assert s["by_type"]["expected"]["chance_per_token"] == pytest.approx(math.exp(-1.5))
    mt = s["pairs"]["misunderstood_minus_topic_change"]["surprise"]
    assert mt["mean"] == 0.0 and mt["n_positive"] == 1 and mt["n_negative"] == 1
    assert s["pairs"]["wrong_assumption_minus_expected"]["surprise"]["mean"] == 0.5
    assert "discrepancy_sampled" not in s["by_type"]["expected"]  # no samples given
    assert s["greedy_guesses"]["opened_pct"] == 100


def test_summary_without_guesses_reports_surprise_only():
    r = {"guess": None, "samples": [],
         "replies": {t: {"surprise": v} for t, v in
                     {"expected": 1.0, "misunderstood": 2.0, "topic_change": 3.0, "wrong_assumption": 2.0}.items()}}
    s = cs.summarize([r, r])
    assert set(s["by_type"]["expected"]) == {"surprise", "chance_per_token"}
    assert "greedy_guesses" not in s
    assert s["pairs"]["misunderstood_minus_topic_change"]["surprise"]["mean"] == -1.0

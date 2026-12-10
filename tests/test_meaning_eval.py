"""Checks for the final meaning evaluation (evaluation/meaning_eval.py): blinding and rating tallies."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import meaning_eval as me  # noqa: E402


def _row(i, preds):
    return {"id": i, "category": "follow_up", "target": "how does it work internally?",
            "context": [{"role": "user", "content": "what is lora"}, {"role": "assistant", "content": "LoRA is..."}],
            "predictions": preds}


def test_sheet_hides_methods_and_merges_identical_predictions(tmp_path):
    rows = [_row(f"ex{i}", {"E1_1b": "what is lora", "E1_8b": "explain the mechanics", "B2_8b": "Here is more",
                            "B2_1b": "x", "B4": "what is lora"}) for i in range(3)]
    me.sheet(rows, tmp_path, n=3, seed=0)
    key = json.loads((tmp_path / "rating_key.json").read_text())
    page = (tmp_path / "rating_sheet.html").read_text()
    assert len(key) == 9  # 3 examples x 3 unique texts (E1_1b and B4 identical, B2_1b not rated)
    merged = [v["methods"] for v in key.values() if len(v["methods"]) == 2]
    assert len(merged) == 3 and all(set(m) == {"E1_1b", "B4"} for m in merged)
    for name in me.ALL:
        assert name not in page  # method names never shown to the rater
    assert "how does it work internally?" in page


def test_ratings_are_credited_to_every_method_sharing_the_text(tmp_path):
    key = {"1.1": {"example_id": "a", "methods": ["E1_1b", "B4"]}, "1.2": {"example_id": "a", "methods": ["E1_8b"]},
           "1.3": {"example_id": "a", "methods": ["B2_8b"]}}
    (tmp_path / "key.json").write_text(json.dumps(key))
    (tmp_path / "r.json").write_text(json.dumps({"1.1": 1, "1.2": 3}))
    res = me.human_ratings(tmp_path / "r.json", tmp_path / "key.json")
    assert res["mean"] == {"E1_1b": 1, "E1_8b": 3, "B4": 1}
    assert res["missing_items"] == ["1.3"]


def test_summary_pairs():
    rows = [{"category": "c", "scores": {m: {"s": v} for m, v in zip(me.ALL, [1, 3, 0, 0, 2])}},
            {"category": "c", "scores": {m: {"s": v} for m, v in zip(me.ALL, [1, 1, 0, 0, 2])}}]
    s = me.summarize_scores(rows, "s", me.ALL)
    assert s["mean"]["E1_8b"] == 2
    assert s["paired"]["E1_8b_minus_B4"]["mean"] == 0
    assert s["paired"]["E1_8b_minus_E1_1b"]["mean"] == 1


def test_rater_text_hides_chat_format_markers():
    raw = "assistant<|end_header_id|>\n\nI apologize.\n\n<|start_header_id|>user<|end_header_id|>\n\nok thanks"
    assert me.for_rater(raw) == "I apologize.\n\nok thanks"
    assert me.for_rater("  plain text  ") == "plain text"

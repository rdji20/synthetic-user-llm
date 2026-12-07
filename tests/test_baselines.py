"""Checks for the B0–B3 baseline scoring (evaluation/baselines.py)."""

import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

import baselines as bl  # noqa: E402
import config  # noqa: E402
from examples import Encoder  # noqa: E402
from model import build_tokenizer  # noqa: E402

ENC = Encoder(build_tokenizer(config.MODELS["dev"]))
EX = {"context": [{"role": "user", "content": "What is LoRA?"},
                  {"role": "assistant", "content": "A fine-tuning method."}],
      "target": "How does it save memory?", "category": "follow_up"}


def full_text(cond):
    prefix, opener, closer, _ = bl.condition_parts(ENC, cond, EX["context"])
    return ENC.tok.decode(prefix + opener + ENC.text(EX["target"]) + closer)


def test_condition_layouts():
    assert full_text("B3").endswith("A fine-tuning method.<user_synthetic>How does it save memory?</user_synthetic><|eot_id|>")
    assert full_text("B2").endswith("A fine-tuning method.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHow does it save memory?<|eot_id|>")
    b1 = full_text("B1")
    assert b1.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nAfter you answer")
    assert b1.endswith("A fine-tuning method.<user_synthetic>How does it save memory?</user_synthetic><|eot_id|>")
    # B1 writes the tags as plain text: the tag token ids must not appear
    prefix, opener, closer, _ = bl.condition_parts(ENC, "B1", EX["context"])
    assert config.USER_SYN_OPEN_ID not in prefix + opener + closer
    assert config.USER_SYN_CLOSE_ID not in prefix + opener + closer


def tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128256, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1)
    return LlamaForCausalLM(cfg).eval()


def test_token_logprobs_match_full_forward():
    m = tiny()
    ids = ENC.context(EX["context"]) + ENC.target(EX["target"])
    start = 10
    got = bl.token_logprobs(m, ids, start)
    with torch.no_grad():
        lp = torch.log_softmax(m(torch.tensor([ids])).logits[0].float(), -1)
    want = [lp[t - 1, ids[t]].item() for t in range(start, len(ids))]
    assert got == pytest.approx(want, abs=1e-4)


def test_score_and_generate_run():
    m = tiny()
    for c in ("B1", "B2", "B3"):
        s = bl.score(m, ENC, c, EX)
        assert 0 <= s["p_opener"] <= 1 and s["reply_nll"] > 0 and 0 <= s["p_closer"] <= 1
    g = bl.generate(m, ENC, "B3", EX)
    assert g["new_tokens"] <= bl.MAX_NEW_TOKENS and isinstance(g["prediction"], str)


@pytest.mark.parametrize("pred,gold,f1", [
    ("how does it save memory", "How does it save memory?", 1.0),
    ("totally different", "How does it save memory?", 0.0),
    ("", "", 1.0),
])
def test_word_f1(pred, gold, f1):
    assert bl.word_f1(pred, gold) == pytest.approx(f1)


def test_e1_layout_and_spontaneous_generation_run():
    assert full_text("E1") == full_text("B3")
    g = bl.generate(tiny(), ENC, "E1", EX)
    assert set(g) >= {"prediction", "opened", "closed", "stopped_after_close"}
    assert g["new_tokens"] <= bl.MAX_NEW_TOKENS + 3


def test_previous_user_message_is_last_user_turn():
    ctx = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "a1"},
           {"role": "user", "content": " second \n"}, {"role": "assistant", "content": "a2"}]
    assert bl.previous_user_message(ctx) == "second"


def test_b4_copy_baseline_runs_without_a_model(tmp_path, monkeypatch):
    rows = [
        {"id": "x-2", "category": "exact_repeat", "target": "fix the bug",
         "context": [{"role": "user", "content": "fix the bug"}, {"role": "assistant", "content": "done"}]},
        {"id": "y-2", "category": "follow_up", "target": "what about Rust?",
         "context": [{"role": "user", "content": "sort a list in C"}, {"role": "assistant", "content": "qsort"}]},
    ]
    data = tmp_path / "d.jsonl"
    data.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(bl, "load", lambda *a, **k: pytest.fail("B4 must not load a model"))
    monkeypatch.setattr(sys, "argv", ["baselines.py", "--data", str(data), "--out", str(tmp_path / "o"),
                                      "--conditions", "B4"])
    bl.main()
    s = __import__("json").loads((tmp_path / "o" / "summary.json").read_text())["all"]["B4"]
    assert s["gen_n"] == 2 and "gen_closed_pct" not in s
    assert s["gen_word_f1_mean"] == pytest.approx(0.5)  # 1.0 on the repeat, 0.0 on the follow-up
    assert s["gen_copies_prev_user_pct"] == 100.0  # by definition B4 always copies


def test_parse_spontaneous_reads_open_guess_close_stop():
    seq = [ENC.open] + ENC.text("thanks!") + [ENC.close, ENC.eot]
    p = bl.parse_spontaneous(ENC, seq)
    assert p["prediction"] == "thanks!" and p["opened"] and p["closed"] and p["stopped_after_close"]
    assert not bl.parse_spontaneous(ENC, [ENC.eot])["opened"]


def test_sample_spontaneous_returns_n_parsed_samples():
    torch.manual_seed(0)
    s = bl.sample_spontaneous(tiny(), ENC, EX, n=3, temperature=1.0, top_p=0.95)
    assert len(s) == 3
    assert all(set(x) >= {"prediction", "opened", "closed", "stopped_after_close"} for x in s)
    assert all(x["new_tokens"] <= bl.MAX_NEW_TOKENS + 3 for x in s)


def test_summary_of_sampled_guesses():
    rows = [{"category": "follow_up", "E1": {
        "prediction": "a", "closed": True, "opened": True, "stopped_after_close": True, "word_f1": 0.0,
        "same_category": True, "copies_prev_user": False,
        "samples": [{"prediction": "x", "opened": True, "stopped_after_close": True, "word_f1": 1.0, "copies_prev_user": False},
                    {"prediction": "x", "opened": True, "stopped_after_close": False, "word_f1": 0.0, "copies_prev_user": True}]}}]
    d = bl.summarize(rows, ("E1",))["all"]["E1"]
    assert d["sampled_n"] == 2 and d["sampled_per_example"] == 2
    assert d["sampled_word_f1_mean"] == 0.5 and d["sampled_best_of_n_word_f1_mean"] == 1.0
    assert d["sampled_copies_prev_user_pct"] == 50.0 and d["sampled_distinct_per_example_mean"] == 1

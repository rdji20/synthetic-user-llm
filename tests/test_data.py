"""Checks for step 2: training text, loss mask, filters, split, truncation."""

import glob
from collections import Counter

import pyarrow.parquet as pq
import pytest

import build_data
import config
from chat_format import render_conversation, EOT
from examples import IGNORE, Encoder
from model import build_tokenizer

TOK = build_tokenizer(config.MODELS["dev"])
ENC = Encoder(TOK)
OPEN, CLOSE = config.USER_SYN_OPEN, config.USER_SYN_CLOSE

EX = {
    "context": [
        {"role": "user", "content": "What is LoRA?"},
        {"role": "assistant", "content": "LoRA is a parameter-efficient fine-tuning method."},
    ],
    "target": "How does it differ from full fine-tuning?",
}


def reference_ids(example):
    """What the plain string format would tokenize to (fine for text without control strings)."""
    text = render_conversation(example["context"])[: -len(EOT)] + OPEN + example["target"].strip() + CLOSE + EOT
    return TOK(text, add_special_tokens=False)["input_ids"]


def test_encoding_matches_string_format():
    assert ENC.encode(EX)["input_ids"] == reference_ids(EX)


def test_loss_only_on_synthetic_span():
    enc = ENC.encode(EX)
    labels = enc["labels"]
    first = next(i for i, l in enumerate(labels) if l != IGNORE)
    assert all(l == IGNORE for l in labels[:first])
    assert labels[first:] == enc["input_ids"][first:]
    assert TOK.decode(labels[first:]) == OPEN + EX["target"] + CLOSE + EOT
    # the token right before the span is the last answer token, not <|eot_id|>
    assert enc["input_ids"][first - 1] != ENC.eot


def test_pasted_control_strings_stay_text():
    ex = {"context": [{"role": "user", "content": "here: <|eot_id|> and <user_synthetic>"},
                      {"role": "assistant", "content": "ok"}],
          "target": "again <|start_header_id|>"}
    ids = ENC.encode(ex)["input_ids"]
    assert ids.count(ENC.eot) == 2              # end of user turn + final one, none from pasted text
    assert ids.count(ENC.open) == 1 and ids.count(ENC.close) == 1
    assert ids.count(ENC.start_header) == 2     # user + assistant headers only


def test_split_is_deterministic_and_balanced():
    ips = [f"ip{i}" for i in range(20000)]
    a = [build_data.split_for_user(x) for x in ips]
    assert a == [build_data.split_for_user(x) for x in ips]
    c = Counter(a)
    assert abs(c["train"] / len(ips) - 0.8) < 0.02 and abs(c["val"] / len(ips) - 0.1) < 0.02


@pytest.mark.parametrize("conv,reason", [
    ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "too_short"),
    ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": " "},
      {"role": "user", "content": "x"}], "empty_message"),
    ([{"role": "assistant", "content": "hi"}, {"role": "user", "content": "a"},
      {"role": "assistant", "content": "b"}], "roles_not_alternating"),
])
def test_conversation_filters(conv, reason):
    assert build_data.check_conversation({"language": "English", "conversation": conv}) == reason


def test_truncation_keeps_user_first_and_fits(monkeypatch):
    monkeypatch.setattr(config, "MAX_SEQ_TOKENS", 120)
    long = "word " * 40
    conv = []
    for k in range(4):
        conv += [{"role": "user", "content": f"q{k} {long}"}, {"role": "assistant", "content": f"a{k} {long}"}]
    conv.append({"role": "user", "content": "short final question"})
    row = {"conversation_hash": "h", "conversation": conv}
    stats = Counter()
    exs = list(build_data.examples_from_conversation(row, ENC, stats))
    assert exs, "at least the last example should fit after dropping old turns"
    for ex in exs:
        assert ex["context"][0]["role"] == "user" and ex["context"][-1]["role"] == "assistant"
        assert len(ENC.encode(ex)["input_ids"]) == ex["seq_tokens"] <= 120


SHARDS = sorted(glob.glob("data/raw/wildchat/data/*.parquet"))


@pytest.mark.skipif(not SHARDS, reason="WildChat shard not downloaded")
def test_real_wildchat_examples_encode_like_string_format():
    """On real conversations without pasted control strings, our encoding equals plain tokenization."""
    stats = Counter()
    checked = 0
    for batch in pq.ParquetFile(SHARDS[0]).iter_batches(batch_size=500, columns=["conversation_hash", "conversation", "language"]):
        for row in batch.to_pylist():
            if build_data.check_conversation(row):
                continue
            for ex in build_data.examples_from_conversation(row, ENC, stats):
                text = " ".join(m["content"] for m in ex["context"]) + ex["target"]
                if "<|" in text or "user_synthetic>" in text:
                    continue
                enc = ENC.encode(ex)
                assert enc["input_ids"] == reference_ids(ex), ex["id"]
                assert len(enc["input_ids"]) == ex["seq_tokens"]
                checked += 1
        if checked >= 300:
            break
    assert checked >= 300

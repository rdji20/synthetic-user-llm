"""Checks for the evaluation-metadata categories and the balanced test subset."""

from collections import Counter

import pytest

from categories import CATEGORIES, categorize
from examples import Encoder
from make_eval_subset import balanced_subset
from model import build_tokenizer
import config


def ctx(user, answer="ok"):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


@pytest.mark.parametrize("context,target,expected", [
    (ctx("write a poem"), "write a poem", "exact_repeat"),
    (ctx("tell me a story of a man who gets a magical wish"),
     "tell me a story of a man who gets a magical wish and by mistake wishes to transform", "rephrase"),
    (ctx("write a poem"), "more please", "short_reply"),
    (ctx("write a poem"), "Thanks!", "short_reply"),
    (ctx("make a script"), "I said make it for me..", "correction"),
    (ctx("what is 2+2"), "No, that's wrong", "correction"),
    (ctx("fix this"), "here:\n```python\nprint(1)\n```", "code"),
    (ctx("hello", "Hi! How can I help?"), "a dino game with html css js", "new_topic"),
    (ctx("what is LoRA", "LoRA is a fine-tuning method"), "how does LoRA save memory?", "follow_up"),
    # regressions found on WildChat samples (2026-12-02)
    (ctx("how long does it take to orbit the sun?", "The time it takes to orbit the sun..."),
     "how long does it take to run in a circle", "follow_up"),
    (ctx("Give me 10 themes in Tarantino movies"), 'Give me 10 themes of a book. No explanation', "follow_up"),
    (ctx("Explain clustering", "Clustering groups data"),
     "Explain the difference between cluster analysis and latent-class analysis", "follow_up"),
])
def test_categorize(context, target, expected):
    assert categorize(context, target) == expected


def test_category_is_not_in_model_input():
    enc = Encoder(build_tokenizer(config.MODELS["dev"]))
    ex = {"context": ctx("hi"), "target": "more please"}
    a = enc.encode(ex)
    b = enc.encode({**ex, "category": "short_reply"})
    assert a == b


def test_balanced_subset_caps_each_category():
    rows = []
    sizes = {"follow_up": 500, "correction": 30, "code": 0, "short_reply": 250}
    for cat, n in sizes.items():
        rows += [{"id": f"{cat}-{i}", "category": cat} for i in range(n)]
    subset, counts = balanced_subset(rows, per_category=100, seed=0)
    c = Counter(r["category"] for r in subset)
    assert c == {"follow_up": 100, "correction": 30, "short_reply": 100}
    assert set(counts) == set(CATEGORIES)
    # same subset regardless of input order
    again, _ = balanced_subset(list(reversed(rows)), per_category=100, seed=0)
    assert [r["id"] for r in again] == [r["id"] for r in subset]

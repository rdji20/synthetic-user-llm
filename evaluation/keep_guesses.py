"""Does keeping the model's own earlier guesses in the context change anything?

In scripts/chat.py (and in training) a guess is thrown away once it is made: the next turn's context has
real messages only. This script tests the other option on held-out test conversations, with no retraining.

For each test conversation with 4 consecutive predicted user turns (u1 a1 u2 a2 u3 a3 u4 a4 -> u5),
the model guesses the next user message after a1, a2, a3 and a4, in two versions:

  A  drop (current): context = real messages only
  B  keep:           context = real messages, plus the model's own earlier B-guesses kept after each
                     assistant answer, exactly as generated: ...a_j<user_synthetic> guess </user_synthetic><|eot_id|>

Every user and assistant message is the real WildChat one in both versions; only the kept guesses differ.
Position 1 is identical in A and B (nothing to keep yet), which is a sanity check.

Measures per position k (1..4):
  guess quality    word F1(guess, real next user message); reply_nll = how surprised the model is by the
                   real next user message after <user_synthetic> (lower = expected it more)
  copying          guess copies the previous real user message (word F1 >= 0.8);
                   guess copies its own previous guess (word F1 >= 0.8), positions 2..4
  assistant        NLL of the real assistant answer a_k (positions 2..4): does the kept guess disturb answers?
  behaviour        opened / closed / stopped_after_close, as in E1

Usage:
    .venv/bin/python evaluation/keep_guesses.py --n 50 --out results/keep_guesses_1b
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evaluation")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import config  # noqa: E402
from baselines import MAX_NEW_TOKENS, token_logprobs, word_f1  # noqa: E402
from examples import Encoder  # noqa: E402
from model import build_tokenizer, set_rows  # noqa: E402

TURNS = (2, 4, 6, 8)  # turn_index of the 4 consecutive examples we need
COPY = 0.8


def pick_conversations(path, n, max_tokens, seed):
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        by[r["conversation_hash"]][r["turn_index"]] = r
    ok = sorted(h for h, d in by.items()
                if all(k in d and d[k]["dropped_messages"] == 0 for k in TURNS) and d[8]["seq_tokens"] <= max_tokens)
    random.Random(seed).shuffle(ok)
    convs = []
    for h in ok[:n]:
        msgs = by[h][8]["context"]  # u1 a1 u2 a2 u3 a3 u4 a4
        users = [m["content"] for m in msgs if m["role"] == "user"] + [by[h][8]["target"]]  # u1..u5
        answers = [m["content"] for m in msgs if m["role"] == "assistant"]  # a1..a4
        convs.append({"hash": h, "users": users, "answers": answers,
                      "categories": [by[h][k]["category"] for k in TURNS]})
    return convs, len(ok)


def prefix_ids(enc, users, answers, kept, k):
    """Ids up to the start of answer k's text: real u1..uk, a1..a(k-1), each a_j followed by kept[j] if any."""
    ids = [enc.bos]
    for j in range(k):
        ids += enc.message("user", users[j])
        if j == k - 1:
            return ids + enc.header("assistant")
        ids += enc.header("assistant") + enc.text(answers[j].strip())
        if kept[j] is not None:
            ids += [enc.open] + kept[j] + [enc.close]
        ids += [enc.eot]


@torch.no_grad()
def guess(model, enc, ids):
    x = torch.tensor([ids], device=model.device)
    new = model.generate(x, max_new_tokens=MAX_NEW_TOKENS + 3, do_sample=False, temperature=None, top_p=None,
                         pad_token_id=enc.eot, eos_token_id=[enc.eot])[0, len(ids):].tolist()
    opened = bool(new) and new[0] == enc.open
    closed = opened and enc.close in new
    stopped = closed and new.index(enc.close) + 1 < len(new) and new[new.index(enc.close) + 1] == enc.eot
    if not opened:
        return {"opened": False, "closed": False, "stopped": False, "ids": None, "text": ""}
    end = new.index(enc.close) if closed else next((i for i, t in enumerate(new) if t == enc.eot), len(new))
    g = new[1:end]
    return {"opened": True, "closed": closed, "stopped": stopped, "ids": g,
            "text": enc.tok.decode(g, skip_special_tokens=False).strip()}


def run_version(model, enc, conv, keep):
    users, answers = conv["users"], conv["answers"]
    kept, rows, prev_guess = [None] * 4, [], None
    for k in range(1, 5):
        pre = prefix_ids(enc, users, answers, kept, k)
        ans = enc.text(answers[k - 1].strip())
        ctx = pre + ans
        g = guess(model, enc, ctx)
        real_next = users[k]
        reply = enc.text(real_next.strip())
        lp_reply = token_logprobs(model, ctx + [enc.open] + reply, len(ctx) + 1)
        row = {
            "k": k, "category": conv["categories"][k - 1], "guess": g["text"], "real_next": real_next,
            "opened": g["opened"], "closed": g["closed"], "stopped": g["stopped"],
            "f1": word_f1(g["text"], real_next),
            "reply_nll": -mean(lp_reply),
            "copy_prev_user": word_f1(g["text"], users[k - 1]) >= COPY if g["opened"] else False,
            "copy_own_prev": (word_f1(g["text"], prev_guess) >= COPY) if (g["opened"] and prev_guess) else None,
            "context_tokens": len(ctx),
        }
        if k > 1:
            row["answer_nll"] = -mean(token_logprobs(model, pre + ans, len(pre)))
        rows.append(row)
        prev_guess = g["text"] if g["opened"] else None
        if keep and g["opened"]:
            kept[k - 1] = g["ids"]
    return rows


def paired(a, b):
    """mean of b - a, with a 95% bootstrap interval over conversations."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(0)
    boots = sorted(mean(rng.choices(d, k=len(d))) for _ in range(2000))
    return {"A": mean(a), "B": mean(b), "B_minus_A": mean(d), "ci95": [boots[50], boots[1949]], "n": len(d)}


def summarize(results):
    def per_conv(version, key, ks, cast=float):
        out = []
        for r in results:
            vals = [cast(x[key]) for x in r[version] if x["k"] in ks and x.get(key) is not None]
            out.append(mean(vals) if vals else None)
        return out

    def pair(key, ks, cast=float):
        a, b = per_conv("A", key, ks, cast), per_conv("B", key, ks, cast)
        keep = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        return paired([x for x, _ in keep], [y for _, y in keep])

    later = (2, 3, 4)
    s = {
        "position_1_identical": all(r["A"][0]["guess"] == r["B"][0]["guess"] for r in results),
        "positions_2_to_4": {
            "f1": pair("f1", later),
            "reply_nll": pair("reply_nll", later),
            "answer_nll": pair("answer_nll", later),
            "copy_prev_user_pct": pair("copy_prev_user", later, lambda v: 100.0 * v),
            "copy_own_prev_guess_pct": pair("copy_own_prev", later, lambda v: 100.0 * v),
            "opened_pct": pair("opened", later, lambda v: 100.0 * v),
            "stopped_after_close_pct": pair("stopped", later, lambda v: 100.0 * v),
            "context_tokens": pair("context_tokens", later),
        },
        "per_position": {},
    }
    for k in (1, 2, 3, 4):
        s["per_position"][k] = {
            v: {"f1": mean(r[v][k - 1]["f1"] for r in results),
                "reply_nll": mean(r[v][k - 1]["reply_nll"] for r in results),
                "copy_prev_user_pct": 100 * mean(r[v][k - 1]["copy_prev_user"] for r in results),
                **({"answer_nll": mean(r[v][k - 1]["answer_nll"] for r in results)} if k > 1 else {})}
            for v in ("A", "B")
        }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODELS["dev"])
    ap.add_argument("--data", default=str(ROOT / "data/processed/dev/test.jsonl"))
    ap.add_argument("--rows", default=str(ROOT / "checkpoints/1b-full/rows.pt"))
    ap.add_argument("--out", default=str(ROOT / "results/keep_guesses_1b"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    convs, eligible = pick_conversations(args.data, args.n, args.max_tokens, args.seed)
    print(f"{eligible} eligible test conversations, using {len(convs)}", flush=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = build_tokenizer(args.model)
    enc = Encoder(tok)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    set_rows(model, torch.load(args.rows))
    model = model.to(device).eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, t0 = [], time.time()
    with open(out / "examples.jsonl", "w") as f:
        for i, conv in enumerate(convs, 1):
            r = {"hash": conv["hash"], "A": run_version(model, enc, conv, keep=False),
                 "B": run_version(model, enc, conv, keep=True)}
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(convs)}  {time.time() - t0:.0f}s", flush=True)

    summary = {"model": args.model, "rows": args.rows, "data": args.data, "n": len(results),
               "eligible": eligible, "seconds": round(time.time() - t0), **summarize(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["positions_2_to_4"], indent=2))


if __name__ == "__main__":
    main()

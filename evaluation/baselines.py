"""Inference-only baselines B0–B3: what the model does with the next user message before any training.

Every condition looks at the same moment: the assistant's answer has just been written (the answer
is WildChat's, given as context). Conditions differ in what may come next:

  B0  original model, nothing added. Is <user_synthetic> ever likely? (its row is an untrained
      reserved slot here). How likely is ending the turn (<|eot_id|>)?
  B1  original model + a system prompt asking it to predict the next user message between the
      tags, written as plain text (the model has no tag tokens).
  B2  original model, its own turn ended and a user header inserted by hand:
      ...answer<|eot_id|><|start_header_id|>user<|end_header_id|>\\n\\n  -> the model writes a user turn.
  B3  the two new tag tokens, mean-initialized, untrained: ...answer<user_synthetic>
  B4  copy baseline, no model: the guess is the user's previous message, unchanged. Only generation
      measures apply (no probabilities). Added because the trained model often repeats that message:
      a guesser worth having has to beat simply copying it.
  E1  the two tag rows after training (--rows checkpoints/.../rows.pt). Same layout as B3, but its
      generation is NOT forced: the model continues from the end of the answer on its own.

Measures, per example (the real next user message is the "reply"):
  p_opener      probability of the opener at the end of the answer (spontaneous initiation)
  reply_nll     mean negative log-likelihood per token of the real reply after the opener
                (lower = model expected this reply more). Reply tokens are identical in B1–B3.
  p_closer      probability of closing correctly right after the real reply (termination)
  generation    (subset) opener forced, greedy up to 64 tokens: does it close, word F1 with the
                real reply, whether the prediction falls in the same category, and whether it
                copies the user's previous message (word F1 with it >= COPY_F1).

Usage:
    .venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl \\
        --out results/baselines_1b --gen-per-category 20
    # trained model only:
    .venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl \\
        --out results/e1_1b --conditions E1 --rows checkpoints/1b-full/rows.pt
    # copy baseline only (no model is loaded, takes seconds):
    .venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl \\
        --out results/copy_baseline_1b --conditions B4
    # trained model, greedy guess plus 5 sampled guesses per generation example:
    .venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl \\
        --out results/e1_sampled_1b --conditions E1,B4 --rows checkpoints/1b-full/rows.pt --samples 5
"""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config  # noqa: E402
from categories import CATEGORIES, categorize  # noqa: E402
from examples import Encoder  # noqa: E402
from model import init_new_token_rows, load, set_rows  # noqa: E402

B1_SYSTEM = (
    "After you answer, predict the user's next message. Right after your answer, write your "
    f"prediction between {config.USER_SYN_OPEN} and {config.USER_SYN_CLOSE}, then end your turn."
)
MAX_NEW_TOKENS = 64


# ---------- what each condition looks like ----------

def condition_parts(enc: Encoder, cond: str, context):
    """(prefix_ids, opener_ids, closer_ids, stop_string) for one condition."""
    if cond == "B1":
        msgs = [{"role": "system", "content": B1_SYSTEM}] + list(context)
        return enc.context(msgs), enc.text(config.USER_SYN_OPEN), enc.text(config.USER_SYN_CLOSE) + [enc.eot], config.USER_SYN_CLOSE
    prefix = enc.context(context)
    if cond == "B2":
        return prefix, [enc.eot] + enc.header("user"), [enc.eot], None
    if cond in ("B0", "B3", "E1"):
        return prefix, [enc.open], [enc.close, enc.eot], None
    raise ValueError(cond)


@torch.no_grad()
def token_logprobs(model, ids: list[int], start: int) -> list[float]:
    """log p(ids[t] | ids[:t]) for t = start .. len(ids)-1."""
    x = torch.tensor([ids], device=model.device)
    logits = model(x, logits_to_keep=len(ids) - start + 1).logits[0, :-1].float()
    lp = torch.log_softmax(logits, dim=-1)
    tgt = x[0, start:]
    return lp.gather(1, tgt[:, None])[:, 0].tolist()


@torch.no_grad()
def next_token_probs(model, ids: list[int], wanted: dict[str, int]):
    x = torch.tensor([ids], device=model.device)
    p = torch.softmax(model(x, logits_to_keep=1).logits[0, -1].float(), dim=-1)
    out = {k: p[v].item() for k, v in wanted.items()}
    out["rank_open"] = int((p > p[wanted["open"]]).sum().item()) + 1
    out["top_token_id"] = int(p.argmax().item())
    return out


def score(model, enc, cond, ex):
    prefix, opener, closer, _ = condition_parts(enc, cond, ex["context"])
    reply = enc.text(ex["target"].strip())
    ids = prefix + opener + reply + closer
    lp = token_logprobs(model, ids, len(prefix))
    a, b = len(opener), len(opener) + len(reply)
    return {
        "p_opener": math.exp(sum(lp[:a])),
        "reply_nll": -mean(lp[a:b]),
        "p_closer": math.exp(sum(lp[b:])),
    }


@torch.no_grad()
def generate_spontaneous(model, enc, ex):
    """E1: continue from the end of the answer with nothing forced. Did it open, write, close, stop?"""
    prefix = enc.context(ex["context"])
    x = torch.tensor([prefix], device=model.device)
    new = model.generate(x, max_new_tokens=MAX_NEW_TOKENS + 3, do_sample=False, temperature=None, top_p=None,
                         pad_token_id=enc.eot, eos_token_id=[enc.eot])[0, x.shape[1]:].tolist()
    return parse_spontaneous(enc, new)


@torch.no_grad()
def sample_spontaneous(model, enc, ex, n: int, temperature: float, top_p: float):
    """E1 with sampling: n independent continuations from the end of the answer, nothing forced."""
    prefix = enc.context(ex["context"])
    x = torch.tensor([prefix], device=model.device)
    outs = model.generate(x, max_new_tokens=MAX_NEW_TOKENS + 3, do_sample=True, temperature=temperature,
                          top_p=top_p, num_return_sequences=n, pad_token_id=enc.eot, eos_token_id=[enc.eot])
    samples = []
    for seq in outs[:, x.shape[1]:].tolist():
        if enc.eot in seq:  # sequences that stopped early are padded with eot: cut after the first one
            seq = seq[: seq.index(enc.eot) + 1]
        samples.append(parse_spontaneous(enc, seq))
    return samples


def parse_spontaneous(enc, new: list[int]) -> dict:
    """Read one continuation: did it open the tag, close it, stop right after, and what is the guess?"""
    opened = bool(new) and new[0] == enc.open
    closed = opened and enc.close in new
    stopped = closed and new.index(enc.close) + 1 < len(new) and new[new.index(enc.close) + 1] == enc.eot
    if opened:
        end = new.index(enc.close) if closed else next((i for i, t in enumerate(new) if t == enc.eot), len(new))
        pred = enc.tok.decode(new[1:end], skip_special_tokens=False)
    else:
        pred = ""
    return {"prediction": pred.strip(), "opened": opened, "closed": closed, "stopped_after_close": stopped,
            "first_token": enc.tok.decode(new[:1]), "new_tokens": len(new)}


@torch.no_grad()
def generate(model, enc, cond, ex):
    if cond == "E1":
        return generate_spontaneous(model, enc, ex)
    prefix, opener, closer, stop = condition_parts(enc, cond, ex["context"])
    x = torch.tensor([prefix + opener], device=model.device)
    kw = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
              pad_token_id=enc.eot, eos_token_id=[closer[0], enc.eot])
    if stop:
        kw.update(stop_strings=[stop], tokenizer=enc.tok)
    new = model.generate(x, **kw)[0, x.shape[1]:].tolist()
    if stop:  # B1: closer is plain text
        text = enc.tok.decode(new, skip_special_tokens=False)
        closed = stop in text
        pred = text.split(stop)[0]
        pred = pred.replace("<|eot_id|>", "")
    else:
        closed = closer[0] in new
        cut = next((i for i, t in enumerate(new) if t in (closer[0], enc.eot)), len(new))
        pred = enc.tok.decode(new[:cut], skip_special_tokens=False)
    return {"prediction": pred.strip(), "closed": closed, "new_tokens": len(new)}


# ---------- comparing a prediction with the real reply ----------

COPY_F1 = 0.8  # a prediction with at least this word F1 against the previous user message counts as a copy


def previous_user_message(context) -> str:
    """The last user message before the assistant's answer: B4's guess, and what 'copying' means."""
    return next(m["content"] for m in reversed(context) if m["role"] == "user").strip()


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def word_f1(pred: str, gold: str) -> float:
    p, g = Counter(words(pred)), Counter(words(gold))
    common = sum((p & g).values())
    if not p or not g:
        return float(p == g)
    if common == 0:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)


# ---------- summary ----------

def summarize(rows, conds):
    def agg(rs):
        out = {"n": len(rs)}
        for c in conds:
            s = [r[c] for r in rs if c in r]
            if not s:
                continue
            d = {}
            for k in ("p_opener", "reply_nll", "p_closer", "p_eot", "p_open"):
                v = [x[k] for x in s if k in x]
                if v:
                    d[f"{k}_mean"] = mean(v)
                    d[f"{k}_median"] = median(v)
            if any("rank_open" in x for x in s):
                d["rank_open_median"] = median(x["rank_open"] for x in s)
            g = [x for x in s if "prediction" in x]
            if g:
                d["gen_n"] = len(g)
                if "closed" in g[0]:
                    d["gen_closed_pct"] = 100 * mean(x["closed"] for x in g)
                d["gen_empty_pct"] = 100 * mean(not x["prediction"] for x in g)
                if "opened" in g[0]:
                    d["gen_opened_pct"] = 100 * mean(x["opened"] for x in g)
                    d["gen_stopped_after_close_pct"] = 100 * mean(x["stopped_after_close"] for x in g)
                d["gen_word_f1_mean"] = mean(x["word_f1"] for x in g)
                d["gen_same_category_pct"] = 100 * mean(x["same_category"] for x in g)
                d["gen_copies_prev_user_pct"] = 100 * mean(x["copies_prev_user"] for x in g)
            sg = [x for x in g if x.get("samples")]
            if sg:  # sampled guesses (E1 with --samples): every sample counts, plus per-example views
                ss = [y for x in sg for y in x["samples"]]
                d["sampled_n"] = len(ss)
                d["sampled_per_example"] = len(sg[0]["samples"])
                d["sampled_opened_pct"] = 100 * mean(y["opened"] for y in ss)
                d["sampled_stopped_after_close_pct"] = 100 * mean(y["stopped_after_close"] for y in ss)
                d["sampled_word_f1_mean"] = mean(y["word_f1"] for y in ss)
                d["sampled_copies_prev_user_pct"] = 100 * mean(y["copies_prev_user"] for y in ss)
                # oracle: the best of the n samples, picked with the real reply (an upper bound, not a usable guesser)
                d["sampled_best_of_n_word_f1_mean"] = mean(max(y["word_f1"] for y in x["samples"]) for x in sg)
                d["sampled_distinct_per_example_mean"] = mean(len({y["prediction"] for y in x["samples"]}) for x in sg)
            out[c] = d
        return out

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {"all": agg(rows), "per_category": {k: agg(by_cat[k]) for k in CATEGORIES if k in by_cat}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=config.MODELS["dev"])
    ap.add_argument("--conditions", default="B0,B1,B2,B3", help="comma list from B0,B1,B2,B3,B4,E1")
    ap.add_argument("--rows", default=None, help="trained rows (rows.pt) for E1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gen-per-category", type=int, default=20)
    ap.add_argument("--samples", type=int, default=0, help="E1 only: sampled guesses per generation example")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    conds = tuple(c.strip() for c in args.conditions.split(","))
    if "E1" in conds and not args.rows:
        raise SystemExit("E1 needs --rows")

    rows = [json.loads(l) for l in open(args.data)][: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps"

    # original model: reserved rows untouched (B0, B1, B2). B4 needs no model.
    if set(conds) - {"B4"}:
        tok, model = load(args.model, device=device, init=False, trainable=False)
        model.eval()
        enc = Encoder(tok)
    gen_seen = Counter()
    for r in rows:
        r["generate"] = gen_seen[r["category"]] < args.gen_per_category
        gen_seen[r["category"]] += r["generate"]

    def progress(tag, i):
        if i % 50 == 0:
            print(f"[{tag}] {i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    torch.manual_seed(args.seed)
    if {"B0", "B1", "B2"} & set(conds):
        for i, r in enumerate(rows):
            if "B0" in conds:
                p = next_token_probs(model, enc.context(r["context"]), {"eot": enc.eot, "open": enc.open})
                r["B0"] = {"p_eot": p["eot"], "p_open": p["open"], "rank_open": p["rank_open"],
                           "top_token": tok.decode([p["top_token_id"]])}
            for c in ("B1", "B2"):
                if c in conds:
                    r[c] = score(model, enc, c, r)
                    if r["generate"]:
                        r[c].update(generate(model, enc, c, r))
            progress("original", i)

    # B3: the two tag rows set to the mean embedding (Minnow init), no training
    # E1: the two tag rows after training
    for c in ("B3", "E1"):
        if c not in conds:
            continue
        if c == "B3":
            init_new_token_rows(model)
        else:
            set_rows(model, torch.load(args.rows))
        for i, r in enumerate(rows):
            r[c] = score(model, enc, c, r)
            r[c]["rank_open"] = next_token_probs(model, enc.context(r["context"]),
                                                {"eot": enc.eot, "open": enc.open})["rank_open"]
            if r["generate"]:
                r[c].update(generate(model, enc, c, r))
                if c == "E1" and args.samples:
                    r[c]["samples"] = sample_spontaneous(model, enc, r, args.samples, args.temperature, args.top_p)
            progress(c, i)

    # B4: copy the previous user message, on the same generation subset as the other conditions
    if "B4" in conds:
        for r in rows:
            r["B4"] = {"prediction": previous_user_message(r["context"])} if r["generate"] else {}

    for r in rows:
        prev = previous_user_message(r["context"])
        for c in conds:
            if c != "B0" and "prediction" in r[c]:
                r[c]["word_f1"] = word_f1(r[c]["prediction"], r["target"])
                r[c]["same_category"] = categorize(r["context"], r[c]["prediction"]) == r["category"]
                r[c]["copies_prev_user"] = word_f1(r[c]["prediction"], prev) >= COPY_F1
            for y in r.get(c, {}).get("samples", []):
                y["word_f1"] = word_f1(y["prediction"], r["target"])
                y["copies_prev_user"] = word_f1(y["prediction"], prev) >= COPY_F1

    with open(out / "examples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "category", "target", *conds)}, ensure_ascii=False) + "\n")
    summary = {"model": args.model, "rows": args.rows, "data": args.data, "n": len(rows),
               "b1_system_prompt": B1_SYSTEM, "max_new_tokens": MAX_NEW_TOKENS,
               "samples": args.samples, "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
               "seconds": round(time.time() - t0), **summarize(rows, conds)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()

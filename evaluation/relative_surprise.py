"""Relative surprise on the WildChat test examples: how much more surprised is the model by the real reply
than by its own guess?

For every example of the balanced test subset that has a greedy guess from the E1 run
(results/e1_sampled_{1b,8b}/examples.jsonl, 140 per model), with the same context, the same trained rows
and unmodified logits:

  S_actual     mean -log p per token of the real next user message, placed where the guess goes
               (the reply_nll of baselines.py, recomputed here so both numbers come from one run)
  S_prediction mean -log p per token of the model's own greedy guess, teacher-forced in the same place
  delta        S_actual - S_prediction (relative surprise). 0 = the real reply was as expected as the guess.

The guess is scored on the exact tokens the model produced: the greedy guess is generated again and its
token ids are used when its text matches the saved guess. If it does not match (different device, e.g. a
GPU run scored on the Mac), the saved text is re-encoded instead and the row is flagged.

Greedy decoding picks the most likely token at every step, so S_prediction is a floor and delta is positive
even for ordinary replies. As a second reference without that bias, the 5 sampled guesses saved with the
E1 run (temperature 1.0, top-p 0.95) are scored the same way: delta_sampled = S_actual - mean S_sample.

Usage:
    .venv/bin/python evaluation/relative_surprise.py --rows checkpoints/1b-full/rows.pt \\
        --examples results/e1_sampled_1b/examples.jsonl --out results/relative_surprise_1b
    # 8B (GPU):
    .venv/bin/python evaluation/relative_surprise.py --model meta-llama/Meta-Llama-3-8B-Instruct \\
        --rows checkpoints/8b-full/rows.pt --examples results/e1_sampled_8b/examples.jsonl \\
        --out results/relative_surprise_8b
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evaluation")]

import config  # noqa: E402
from baselines import MAX_NEW_TOKENS, score, token_logprobs  # noqa: E402
from examples import Encoder  # noqa: E402
from model import load, set_rows  # noqa: E402


@torch.no_grad()
def greedy_guess_ids(model, enc, prefix: list[int]) -> list[int]:
    """Same call as baselines.generate_spontaneous, returning the guess tokens (after the opener)."""
    x = torch.tensor([prefix], device=model.device)
    new = model.generate(x, max_new_tokens=MAX_NEW_TOKENS + 3, do_sample=False, temperature=None, top_p=None,
                         pad_token_id=enc.eot, eos_token_id=[enc.eot])[0, x.shape[1]:].tolist()
    if not new or new[0] != enc.open:
        return []
    end = new.index(enc.close) if enc.close in new else next((i for i, t in enumerate(new) if t == enc.eot), len(new))
    return new[1:end]


def nll_of_ids(model, enc, prefix: list[int], span: list[int]) -> float:
    """Mean -log p per token of span, placed right after the opener (same layout as score() in baselines.py)."""
    lp = token_logprobs(model, prefix + [enc.open] + span, len(prefix))
    return -mean(lp[1:1 + len(span)])


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def boot_ci(xs, n=10000, seed=0):
    rng = random.Random(seed)
    ms = sorted(mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return [ms[int(0.025 * n)], ms[int(0.975 * n)]]


def describe(rs):
    d = [r["delta"] for r in rs]
    out = {"n": len(rs),
           "S_actual": mean(r["S_actual"] for r in rs),
           "S_prediction": mean(r["S_prediction"] for r in rs),
           "delta_mean": mean(d), "delta_median": median(d), "delta_ci95": boot_ci(d),
           "delta_positive_pct": 100 * mean(x > 0 for x in d)}
    ds = [r["delta_sampled"] for r in rs if r["delta_sampled"] is not None]
    if ds:
        out.update({"S_samples": mean(r["S_samples"] for r in rs if r["S_samples"] is not None),
                    "delta_sampled_mean": mean(ds), "delta_sampled_median": median(ds),
                    "delta_sampled_ci95": boot_ci(ds), "delta_sampled_positive_pct": 100 * mean(x > 0 for x in ds)})
    return out


def summarize(rs):
    s = {"all": describe(rs)}
    groups = defaultdict(lambda: defaultdict(list))
    for r in rs:
        groups["category"][r["category"]].append(r)
        groups["guess_closed"][str(r["closed"])].append(r)
        groups["guess_copies_prev_user"][str(r["copies_prev_user"])].append(r)
    for g, d in groups.items():
        s[g] = {k: describe(v) for k, v in sorted(d.items())}
    col = lambda k: [r[k] for r in rs]  # noqa: E731
    s["spearman"] = {
        "delta_vs_S_actual": spearman(col("delta"), col("S_actual")),
        "S_prediction_vs_S_actual": spearman(col("S_prediction"), col("S_actual")),
        "delta_vs_word_f1": spearman(col("delta"), col("word_f1")),
        "S_actual_vs_word_f1": spearman(col("S_actual"), col("word_f1")),
        "S_prediction_vs_word_f1": spearman(col("S_prediction"), col("word_f1")),
    }
    rs_s = [r for r in rs if r["delta_sampled"] is not None]
    s["spearman"]["delta_sampled_vs_S_actual"] = spearman([r["delta_sampled"] for r in rs_s], [r["S_actual"] for r in rs_s])
    s["spearman"]["delta_sampled_vs_word_f1"] = spearman([r["delta_sampled"] for r in rs_s], [r["word_f1"] for r in rs_s])
    s["checks"] = {
        "regenerated_same_guess_pct": 100 * mean(r["regenerated_same"] for r in rs),
        "max_abs_diff_S_actual_vs_saved_reply_nll": max(abs(r["S_actual"] - r["saved_reply_nll"]) for r in rs),
        "mean_abs_diff_S_prediction_exact_vs_reencoded": mean(
            abs(r["S_prediction"] - r["S_prediction_reencoded"]) for r in rs),
    }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODELS["dev"])
    ap.add_argument("--rows", required=True, help="trained rows (rows.pt) used for the E1 run")
    ap.add_argument("--examples", required=True, help="examples.jsonl of the E1 run (results/e1_sampled_*)")
    ap.add_argument("--data", default=str(ROOT / "data/processed/dev/test_balanced.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    contexts = {r["id"]: r["context"] for r in map(json.loads, open(args.data))}
    saved = [r for r in map(json.loads, open(args.examples)) if r["E1"].get("prediction")][: args.limit]

    device = "cuda" if torch.cuda.is_available() else "mps"
    tok, model = load(args.model, device=device, init=False, trainable=False)
    set_rows(model, torch.load(args.rows))
    model.eval()
    enc = Encoder(tok)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    with open(out / "examples.jsonl", "w") as f:
        for i, r in enumerate(saved, 1):
            e1, ctx = r["E1"], contexts[r["id"]]
            prefix = enc.context(ctx)
            s_actual = score(model, enc, "E1", {"context": ctx, "target": r["target"]})["reply_nll"]
            s_pred_re = score(model, enc, "E1", {"context": ctx, "target": e1["prediction"]})["reply_nll"]
            ids = greedy_guess_ids(model, enc, prefix)
            same = enc.tok.decode(ids, skip_special_tokens=False).strip() == e1["prediction"]
            s_pred = nll_of_ids(model, enc, prefix, ids) if same and ids else s_pred_re
            samples = [y for y in e1.get("samples", []) if y["opened"] and y["prediction"]]
            s_samples = (mean(score(model, enc, "E1", {"context": ctx, "target": y["prediction"]})["reply_nll"]
                              for y in samples) if samples else None)
            row = {"id": r["id"], "category": r["category"], "target": r["target"], "prediction": e1["prediction"],
                   "closed": e1["closed"], "copies_prev_user": e1["copies_prev_user"], "word_f1": e1["word_f1"],
                   "S_actual": s_actual, "S_prediction": s_pred, "delta": s_actual - s_pred,
                   "S_samples": s_samples, "delta_sampled": None if s_samples is None else s_actual - s_samples,
                   "n_samples_scored": len(samples), "regenerated_same": same,
                   "S_prediction_reencoded": s_pred_re, "saved_reply_nll": e1["reply_nll"]}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(saved)}  {time.time() - t0:.0f}s", flush=True)

    summary = {"model": args.model, "rows": args.rows, "examples": args.examples, "data": args.data,
               "device": device, "seconds": round(time.time() - t0), **summarize(rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("all", "spearman", "checks")}, indent=2))


if __name__ == "__main__":
    main()

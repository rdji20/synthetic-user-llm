"""Experiment 5, controlled scenarios: do surprise and discrepancy tell a misunderstanding apart from an
unexpected but harmless user reply?

Each scenario (evaluation/scenarios/controlled_v1.json) is a request with two meanings, a fixed assistant
answer that takes one of them, and four designed user replies: expected, misunderstood, topic_change,
wrong_assumption. The trained model sees [user request, assistant answer] and, nothing forced, writes its
own guess of the next user message (greedy, plus sampled guesses). Then, for every designed reply:

- surprise: how unlikely the model finds the reply when it is placed where its guess goes
  (mean negative log-probability per token, the same number as reply_nll in baselines.py; lower = expected).
  Also reported as the average chance per token, exp(-surprise).
- discrepancy: how different the model's generated guess is from the reply, as 1 - word overlap
  (word F1, as in baselines.py), for the greedy guess and averaged over the sampled guesses.

The guess depends only on the request and the answer, so all four replies of a scenario are compared with
the same guess. Comparisons are paired within scenarios.

Usage (1B on the Mac):
  .venv/bin/python evaluation/controlled_scenarios.py --rows checkpoints/1b-full/rows.pt \
      --out results/controlled_1b
8B (GPU):
  .venv/bin/python evaluation/controlled_scenarios.py --model meta-llama/Meta-Llama-3-8B-Instruct \
      --rows checkpoints/8b-full/rows.pt --out results/controlled_8b

Original model, no training (--condition B2, as in baselines.py): the reply is placed where the untrained
model naturally expects the next user message, after `<|eot_id|>` and its own user header, and only its
surprise is measured (the untrained model writes no guess, so there is no discrepancy). This tells whether
the trained tags add anything to the surprise signal:
  .venv/bin/python evaluation/controlled_scenarios.py --condition B2 --out results/controlled_original_1b
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evaluation")]

import config  # noqa: E402
from baselines import generate_spontaneous, sample_spontaneous, score, word_f1  # noqa: E402
from examples import Encoder  # noqa: E402
from model import build_tokenizer, set_rows  # noqa: E402

TYPES = ("expected", "misunderstood", "topic_change", "wrong_assumption")
# paired comparisons reported in the summary: (first type, second type) -> first minus second
PAIRS = [("misunderstood", "topic_change"), ("misunderstood", "expected"), ("topic_change", "expected"),
         ("wrong_assumption", "expected")]


def load_scenarios(path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    for s in data["scenarios"]:
        missing = set(TYPES) - set(s["replies"])
        if missing:
            raise ValueError(f"scenario {s['id']} lacks replies: {missing}")
    return data["scenarios"]


def context(s) -> list[dict]:
    return [{"role": "user", "content": s["user"]}, {"role": "assistant", "content": s["assistant"]}]


def run_scenario(model, enc, s, samples: int, temperature: float, top_p: float, condition: str = "E1") -> dict:
    """E1: trained tags, surprise + the model's own guesses + discrepancy. B2: original model, surprise only."""
    ctx = context(s)
    if condition == "E1":
        greedy = generate_spontaneous(model, enc, {"context": ctx})
        sampled = sample_spontaneous(model, enc, {"context": ctx}, samples, temperature, top_p) if samples else []
    else:
        greedy, sampled = None, []
    replies = {}
    for t in TYPES:
        reply = s["replies"][t]
        surprise = score(model, enc, condition, {"context": ctx, "target": reply})["reply_nll"]
        replies[t] = {"reply": reply, "surprise": surprise, "chance_per_token": math.exp(-surprise)}
        if greedy is not None:
            replies[t]["discrepancy_greedy"] = 1 - word_f1(greedy["prediction"], reply)
            replies[t]["discrepancy_sampled"] = (mean(1 - word_f1(y["prediction"], reply) for y in sampled)
                                                 if sampled else None)
    return {"id": s["id"], "meanings": s["meanings"], "guess": greedy, "samples": sampled, "replies": replies}


def paired(diffs: list[float], n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean difference, paired bootstrap 95% CI, and how many scenarios go each way."""
    rng = random.Random(seed)
    boots = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(n_boot))
    return {"mean": mean(diffs), "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]],
            "n": len(diffs), "n_positive": sum(d > 0 for d in diffs), "n_negative": sum(d < 0 for d in diffs)}


def summarize(results: list[dict]) -> dict:
    has_guess = bool(results) and results[0]["guess"] is not None
    measures = ["surprise"] + (["discrepancy_greedy"] if has_guess else [])
    if has_guess and results[0]["samples"]:
        measures.append("discrepancy_sampled")
    by_type = {t: {m: mean(r["replies"][t][m] for r in results) for m in measures} for t in TYPES}
    for t in TYPES:
        by_type[t]["chance_per_token"] = math.exp(-by_type[t]["surprise"])
    pairs = {f"{a}_minus_{b}": {m: paired([r["replies"][a][m] - r["replies"][b][m] for r in results])
                                for m in measures} for a, b in PAIRS}
    out = {"n_scenarios": len(results), "by_type": by_type, "pairs": pairs}
    if has_guess:
        g = [r["guess"] for r in results]
        out["greedy_guesses"] = {"opened_pct": 100 * mean(x["opened"] for x in g),
                                 "stopped_after_close_pct": 100 * mean(x["stopped_after_close"] for x in g)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODELS["dev"])
    ap.add_argument("--condition", default="E1", choices=["E1", "B2"],
                    help="E1 = trained tags (needs --rows); B2 = original model, reply after its user header")
    ap.add_argument("--rows", default=None, help="trained rows (rows.pt), for E1")
    ap.add_argument("--scenarios", default=str(ROOT / "evaluation/scenarios/controlled_v1.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.condition == "E1" and not args.rows:
        raise SystemExit("E1 needs --rows")
    if args.condition == "B2" and args.rows:
        raise SystemExit("B2 is the original model: do not pass --rows")

    scenarios = load_scenarios(args.scenarios)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    enc = Encoder(build_tokenizer(args.model))
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    if args.condition == "E1":
        set_rows(model, torch.load(args.rows))
    model = model.to(device).eval()
    torch.manual_seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, t0 = [], time.time()
    with open(out / "examples.jsonl", "w") as f:
        for i, s in enumerate(scenarios, 1):
            r = run_scenario(model, enc, s, args.samples, args.temperature, args.top_p, args.condition)
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            guess = r["guess"]["prediction"] if r["guess"] else "(none: original model)"
            print(f"{i}/{len(scenarios)} {s['id']}: guess = {guess!r}  ({time.time() - t0:.0f}s)", flush=True)

    summary = {"model": args.model, "condition": args.condition, "rows": args.rows, "scenarios": args.scenarios, "samples": args.samples,
               "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
               "seconds": round(time.time() - t0), **summarize(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["by_type"], indent=2))


if __name__ == "__main__":
    main()

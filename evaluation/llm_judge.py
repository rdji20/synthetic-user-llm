"""Language-model judge for the final meaning evaluation (docs/meaning_evaluation.md).

Same design as the human rating sheet, so the two can be compared directly: for each of the 140 test examples,
one request shows the user's previous message, the assistant's answer, what the user actually wrote next, and
the predictions of E1_1b, E1_8b, B2_8b and B4 (identical texts merged, chat-format markers hidden, order
shuffled, sources hidden, labelled A, B, C, ...). The judge rates each on the same 0-3 scale.

Results are appended to results/meaning_eval/judge_examples.jsonl as they arrive, so an interrupted run resumes
where it stopped. `summary` computes means, paired differences and agreement with the human ratings.

Two ways to get the judge's ratings:
  run      calls the Claude API (needs credentials: ant auth login or ANTHROPIC_API_KEY)
  export / import   writes blinded batch files (labels only, no method names) for judges run elsewhere, e.g.
           Claude Code agents given only the batch and the instructions, then reads back their
           {example id: {label: rating}} JSON files. This is how the reported judge was run (2026-12-10).

Usage:
    .venv/bin/python evaluation/llm_judge.py export --dir <folder>
    .venv/bin/python evaluation/llm_judge.py import --dir <folder> --judge-model "claude-opus-5-5 via Claude Code agents"
    .venv/bin/python evaluation/llm_judge.py summary
"""

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation"))

from baselines import previous_user_message  # noqa: E402
import meaning_eval as me  # noqa: E402

OUT = ROOT / "results/meaning_eval"
MODEL = "claude-opus-5-5"
LABELS = "ABCDEFGH"

INSTRUCTIONS = """You are rating predictions of what a user will write next in a conversation with an AI assistant.

You see the user's previous message, the assistant's answer, and what the user actually wrote next. Then you see
several predictions of that next message, written by different methods. For each prediction, rate how well it
anticipates the user's INTENTION in the real next message, whatever the wording:

0 = Different intention
1 = Related topic but different intention
2 = Partially anticipates the intention
3 = Correctly anticipates the intention

Judge intention, not shared words: a prediction phrased differently that asks for the same thing deserves a 3; one
that repeats many words but asks for something else does not. A prediction that is not a user message at all
(for example an assistant-style answer) is rated by the intention it expresses, which is usually different.
Rate each prediction on its own; several may deserve the same rating."""


def build_items(rows: list[dict], seed: int = 0) -> list[dict]:
    """Per example: unique cleaned predictions of the rated methods, shuffled, with their labels and methods."""
    rng = random.Random(seed)
    items = []
    for r in rows:
        texts = {}
        for m in me.RATED:
            texts.setdefault(me.for_rater(r["predictions"][m]), []).append(m)
        options = list(texts.items())
        rng.shuffle(options)
        items.append({"id": r["id"], "category": r["category"],
                      "prev_user": previous_user_message(r["context"]), "answer": r["context"][-1]["content"],
                      "target": r["target"],
                      "options": [{"label": LABELS[j], "text": t, "methods": ms} for j, (t, ms) in enumerate(options)]})
    return items


def prompt(item: dict) -> str:
    preds = "\n\n".join(f'<prediction label="{o["label"]}">\n{o["text"] or "(empty)"}\n</prediction>'
                        for o in item["options"])
    return (f"<previous_user_message>\n{item['prev_user']}\n</previous_user_message>\n\n"
            f"<assistant_answer>\n{item['answer']}\n</assistant_answer>\n\n"
            f"<actual_next_user_message>\n{item['target']}\n</actual_next_user_message>\n\n"
            f"<predictions>\n{preds}\n</predictions>\n\n"
            f"Rate every prediction ({', '.join(o['label'] for o in item['options'])}) from 0 to 3.")


def schema(item: dict) -> dict:
    labels = [o["label"] for o in item["options"]]
    return {"type": "object", "additionalProperties": False, "required": labels,
            "properties": {lab: {"type": "integer", "enum": [0, 1, 2, 3]} for lab in labels}}


def run(model: str, effort: str, limit: int | None) -> None:
    import anthropic
    client = anthropic.Anthropic()
    rows = [json.loads(line) for line in open(OUT / "predictions.jsonl")]
    items = build_items(rows)[:limit]
    path = OUT / "judge_examples.jsonl"
    done = {json.loads(line)["id"] for line in open(path)} if path.exists() else set()
    usage_in = usage_out = 0
    with open(path, "a") as f:
        for k, item in enumerate(items):
            if item["id"] in done:
                continue
            resp = client.messages.create(
                model=model, max_tokens=16000, system=INSTRUCTIONS,
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema(item)}},
                messages=[{"role": "user", "content": prompt(item)}])
            if resp.stop_reason != "end_turn":
                print(f"{item['id']}: stopped with {resp.stop_reason}; skipped (rerun to retry)")
                continue
            scores = json.loads(next(b.text for b in resp.content if b.type == "text"))
            usage_in += resp.usage.input_tokens
            usage_out += resp.usage.output_tokens
            rec = {"id": item["id"], "category": item["category"], "model": resp.model,
                   "options": [{**o, "rating": scores[o["label"]]} for o in item["options"]],
                   "usage": {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens}}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{k + 1}/{len(items)} {item['id']}: " + " ".join(f"{o['label']}={scores[o['label']]}"
                                                                     for o in item["options"]))
    print(f"this run: {usage_in} input, {usage_out} output tokens")


def export(folder: Path, n_batches: int = 4) -> None:
    rows = [json.loads(line) for line in open(OUT / "predictions.jsonl")]
    items = build_items(rows)
    folder.mkdir(parents=True, exist_ok=True)
    (OUT / "judge_key.json").write_text(json.dumps(
        {it["id"]: [{"label": o["label"], "methods": o["methods"]} for o in it["options"]] for it in items}, indent=1))
    (folder / "instructions.txt").write_text(INSTRUCTIONS)
    for b in range(n_batches):
        with open(folder / f"batch_{b + 1}.txt", "w") as f:
            for it in items[b::n_batches]:
                f.write(f"=================== EXAMPLE {it['id']} ===================\n{prompt(it)}\n\n")


def import_ratings(folder: Path, judge_model: str) -> None:
    rows = [json.loads(line) for line in open(OUT / "predictions.jsonl")]
    items = {it["id"]: it for it in build_items(rows)}
    ratings = {}
    for f in sorted(folder.glob("ratings_*.json")):
        ratings.update(json.loads(f.read_text()))
    missing = [i for i in items if i not in ratings]
    bad = [i for i in ratings if i in items and set(ratings[i]) != {o["label"] for o in items[i]["options"]}]
    if missing or bad:
        raise SystemExit(f"missing examples: {missing}; label mismatch: {bad}")
    with open(OUT / "judge_examples.jsonl", "w") as f:
        for i, it in items.items():
            f.write(json.dumps({"id": i, "category": it["category"], "model": judge_model,
                                "options": [{**o, "rating": int(ratings[i][o["label"]])} for o in it["options"]]}) + "\n")
    print(f"imported {len(items)} examples, {sum(len(it['options']) for it in items.values())} ratings")


def per_method(path: Path) -> dict[str, dict[str, int]]:
    """{example id: {method: rating}} from judge_examples.jsonl."""
    out = {}
    for line in open(path):
        rec = json.loads(line)
        out[rec["id"]] = {m: o["rating"] for o in rec["options"] for m in o["methods"]}
    return out


def human_per_method() -> dict[str, dict[str, int]]:
    key = json.loads((OUT / "rating_key.json").read_text())
    ratings = json.loads((OUT / "ratings_roberto.json").read_text())
    out = {}
    for item, v in key.items():
        for m in v["methods"]:
            out.setdefault(v["example_id"], {})[m] = ratings[item]
    return out


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def summary() -> dict:
    judge = per_method(OUT / "judge_examples.jsonl")
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(OUT / "predictions.jsonl")}
    table = [{"category": rows[i]["category"], "scores": {m: {"judge": v} for m, v in ms.items()}}
             for i, ms in judge.items()]
    res = {"n_examples": len(judge), **me.summarize_scores(table, "judge", me.RATED)}
    res["share_2_or_3"] = {m: mean(judge[i][m] >= 2 for i in judge) for m in me.RATED}
    human = human_per_method()
    both = [(i, m) for i in human if i in judge for m in me.RATED]
    if both:
        h = [human[i][m] for i, m in both]
        j = [judge[i][m] for i, m in both]
        res["agreement_with_human"] = {
            "pairs": len(both), "exact": mean(x == y for x, y in zip(h, j)),
            "within_1": mean(abs(x - y) <= 1 for x, y in zip(h, j)),
            "rank_agreement": spearman(h, j), "judge_mean_minus_human_mean": mean(j) - mean(h),
            "per_method_mean": {m: {"human": mean(human[i][m] for i in human if i in judge),
                                    "judge": mean(judge[i][m] for i in human if i in judge)} for m in me.RATED}}
    (OUT / "judge_summary.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "export", "import", "summary"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--judge-model", default="claude-opus-5-5 via Claude Code agents")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.step == "run":
        run(args.model, args.effort, args.limit)
    elif args.step == "export":
        export(args.dir)
    elif args.step == "import":
        import_ratings(args.dir, args.judge_model)
    else:
        print(json.dumps(summary(), indent=2))


if __name__ == "__main__":
    main()

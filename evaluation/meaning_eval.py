"""Final evaluation: do the predicted user messages anticipate the real one in *meaning*, not just in words?

Uses only predictions that already exist (no new generation, no training), on the 140 test examples that got
generated predictions (20 per category, results/*/examples.jsonl). Methods compared:

  E1_1b  trained tags, Llama 3.2 1B          (results/e1_sampled_1b, greedy guess)
  E1_8b  trained tags, Llama 3 8B             (results/e1_sampled_8b, greedy guess)
  B2_8b  original 8B, continued after its own user header, no training (results/baselines_8b)
  B2_1b  original 1B, same                    (results/baselines_1b)
  B4     no model: the user's previous message (copy baseline)

Steps (each writes into --out, default results/meaning_eval):
  collect    predictions.jsonl: one row per example with context, real message and every method's prediction
  bertscore  BERTScore F1 (roberta-large, rescaled with baseline) between each prediction and the real message,
             plus word F1 for comparison; bertscore_summary.json with means and paired differences
  sheet      human rating sheet for 50 random examples (seed 0): rating_sheet.html (open in a browser; the
             methods are hidden and shuffled, identical predictions are rated once) and rating_key.json
             (which text came from which method; do not open before rating)
  ratings    reads the exported ratings JSON and reports mean rating per method

Rating scale (human and language-model judge):
  0 different intention / 1 related topic but different intention / 2 partially anticipates the intention /
  3 correctly anticipates the intention

  .venv/bin/python evaluation/meaning_eval.py collect bertscore sheet
  .venv/bin/python evaluation/meaning_eval.py ratings --ratings ~/Downloads/ratings.json
"""

import argparse
import html
import json
import random
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evaluation")]

from baselines import previous_user_message, word_f1  # noqa: E402

METHODS = {  # name -> (results folder, condition key)
    "E1_1b": ("e1_sampled_1b", "E1"),
    "E1_8b": ("e1_sampled_8b", "E1"),
    "B2_8b": ("baselines_8b", "B2"),
    "B2_1b": ("baselines_1b", "B2"),
}
ALL = list(METHODS) + ["B4"]
RATED = ["E1_1b", "E1_8b", "B2_8b", "B4"]  # shown to people (and the judge): the methods in the final comparison
SCALE = {0: "Different intention", 1: "Related topic, different intention",
         2: "Partially anticipates the intention", 3: "Correctly anticipates the intention"}
COMPARISONS = [("E1_8b", "E1_1b"), ("E1_8b", "B2_8b"), ("E1_8b", "B4"), ("E1_1b", "B2_1b"), ("E1_1b", "B4")]


def read(path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(path))}


def collect(results: Path, data: Path) -> list[dict]:
    """One row per generated example: context, real next message, and every method's prediction."""
    loaded = {m: read(results / folder / "examples.jsonl") for m, (folder, _) in METHODS.items()}
    ctx = read(data)
    ids = None
    for m, (_, cond) in METHODS.items():
        got = {i for i, r in loaded[m].items() if "prediction" in r.get(cond, {})}
        ids = got if ids is None else ids
        if got != ids:
            raise ValueError(f"{m} has predictions for different examples")
    rows = []
    for i in sorted(ids):
        ex = ctx[i]
        preds = {m: loaded[m][i][cond]["prediction"] for m, (_, cond) in METHODS.items()}
        preds["B4"] = previous_user_message(ex["context"])
        rows.append({"id": i, "category": ex["category"], "context": ex["context"], "target": ex["target"],
                     "predictions": preds})
    return rows


def paired(diffs: list[float], n_boot: int = 10000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    boots = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(n_boot))
    return {"mean": mean(diffs), "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]], "n": len(diffs)}


def summarize_scores(rows: list[dict], key: str, methods: list[str]) -> dict:
    """Mean of row['scores'][method][key] per method (overall and per category) and paired differences."""
    def m_of(rs, m):
        return mean(r["scores"][m][key] for r in rs)
    cats = sorted({r["category"] for r in rows})
    return {
        "mean": {m: m_of(rows, m) for m in methods},
        "per_category": {c: {m: m_of([r for r in rows if r["category"] == c], m) for m in methods} for c in cats},
        "paired": {f"{a}_minus_{b}": paired([r["scores"][a][key] - r["scores"][b][key] for r in rows])
                   for a, b in COMPARISONS if a in methods and b in methods},
    }


def bertscore(rows: list[dict]) -> None:
    """Adds row['scores'][method] = {'bertscore_f1', 'word_f1'} in place."""
    # Empty predictions are not sent to bert_score (0.3.13 crashes on an empty sentence with transformers 5). Its own
    # rule (raw score 0) would give −4.9 after rescaling, far below the worst real prediction (−0.76), so one empty
    # guess would dominate a mean. An empty prediction instead gets the lowest score of any real prediction.
    from bert_score import BERTScorer
    scorer = BERTScorer(lang="en", rescale_with_baseline=True, batch_size=32)
    cands, refs, where = [], [], []
    for r in rows:
        r.setdefault("scores", {})
        for m in ALL:
            c = r["predictions"][m]
            r["scores"][m] = {"word_f1": word_f1(c, r["target"]), "bertscore_f1": None, "empty": not c.strip()}
            if c.strip():
                cands.append(c)
                refs.append(r["target"])
                where.append((r, m))
    _, _, f = scorer.score(cands, refs)
    for (r, m), v in zip(where, f.tolist()):
        r["scores"][m]["bertscore_f1"] = v
    floor = min(f.tolist())
    for r in rows:
        for s in r["scores"].values():
            if s["bertscore_f1"] is None:
                s["bertscore_f1"] = floor


_HEADER = re.compile(r"(?:<\|start_header_id\|>)*\s*(?:system|user|assistant)?\s*<\|end_header_id\|>")
_SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def for_rater(text: str) -> str:
    """Text as shown to the rater: chat-format markers (e.g. "assistant<|end_header_id|>"), which only the
    original model writes and which would reveal the method, are removed; the words are left as they are."""
    text = _SPECIAL.sub("", _HEADER.sub("\n", text))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def sheet(rows: list[dict], out: Path, n: int, seed: int) -> None:
    """Blinded rating sheet: per example, the unique predicted texts of RATED methods in random order."""
    rng = random.Random(seed)
    chosen = rng.sample(rows, n)
    items, key = [], {}
    for k, r in enumerate(chosen):
        texts = {}
        for m in RATED:
            texts.setdefault(for_rater(r["predictions"][m]), []).append(m)
        options = list(texts.items())
        rng.shuffle(options)
        for j, (text, methods) in enumerate(options):
            item_id = f"{k + 1}.{j + 1}"
            key[item_id] = {"example_id": r["id"], "methods": methods}
            items.append({"item": item_id, "example": k + 1, "text": text})
        r["_k"] = k + 1
    examples = [{"k": r["_k"], "prev_user": previous_user_message(r["context"]),
                 "answer": r["context"][-1]["content"], "target": r["target"]} for r in chosen]
    (out / "rating_key.json").write_text(json.dumps(key, indent=1))
    (out / "rating_sheet.html").write_text(render_sheet(examples, items))
    print(f"rating sheet: {len(chosen)} examples, {len(items)} texts to rate (identical predictions merged)")


def render_sheet(examples: list[dict], items: list[dict]) -> str:
    esc = html.escape
    by_ex = {}
    for it in items:
        by_ex.setdefault(it["example"], []).append(it)
    blocks = []
    for e in examples:
        opts = "".join(
            f'<div class="item" data-item="{it["item"]}"><div class="pred">{esc(it["text"]) or "<i>(empty)</i>"}</div>'
            + "".join(f'<button data-v="{v}" title="{esc(SCALE[v])}">{v}</button>' for v in SCALE)
            + "</div>" for it in by_ex[e["k"]])
        blocks.append(
            f'<section><h2>Example {e["k"]} of {len(examples)}</h2>'
            f'<p class="lab">User\'s previous message</p><div class="box">{esc(e["prev_user"])}</div>'
            f'<p class="lab">Assistant\'s answer</p><div class="box answer">{esc(e["answer"])}</div>'
            f'<p class="lab">What the user actually wrote next</p><div class="box target">{esc(e["target"])}</div>'
            f'<p class="lab">Predictions: how well does each anticipate the user\'s intention?</p>{opts}</section>')
    scale = " · ".join(f"<b>{v}</b> {esc(t)}" for v, t in SCALE.items())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Rating sheet: anticipated user messages</title>
<style>
body{{font-family:-apple-system,system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px 16px 90px;line-height:1.4}}
.box{{white-space:pre-wrap;background:#f4f4f6;border-radius:6px;padding:8px 10px;margin-bottom:6px}}
.answer{{max-height:180px;overflow:auto}} .target{{background:#e7f3ea}} .lab{{font-size:12px;color:#666;margin:10px 0 2px}}
.item{{display:flex;gap:6px;align-items:center;border-top:1px solid #ddd;padding:6px 0}} .pred{{flex:1;white-space:pre-wrap}}
button{{width:34px;height:30px;border:1px solid #bbb;background:#fff;border-radius:5px;cursor:pointer}}
button.on{{background:#2b6cb0;color:#fff;border-color:#2b6cb0}} section{{margin-bottom:34px}}
#bar{{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ccc;padding:8px 16px;font-size:13px}}
</style></head><body>
<h1>Anticipated user messages: rating sheet</h1>
<p>For each example, read the conversation and what the user actually wrote next. Then rate each prediction by
how well it anticipates the user's <b>intention</b>, whatever the wording. The predictions come from different
methods, in random order; which is which is hidden.</p><p>{scale}</p>
{''.join(blocks)}
<div id="bar"><span id="count"></span> &nbsp; <button style="width:auto;padding:0 10px" id="exp">Export ratings</button>
 &nbsp; Ratings are saved in this browser as you go.</div>
<script>
const K="rating_sheet_v1", total={len(items)}; let r={{}};
try {{ r=JSON.parse(localStorage.getItem(K)||"{{}}"); }} catch(e) {{}}  // storage off: ratings live in memory, export still works
function save(){{ try {{ localStorage.setItem(K,JSON.stringify(r)); }} catch(e) {{}} }}
function paint(){{document.querySelectorAll('.item').forEach(d=>d.querySelectorAll('button').forEach(b=>
 b.classList.toggle('on',r[d.dataset.item]===+b.dataset.v)));
 document.getElementById('count').textContent=Object.keys(r).length+" of "+total+" rated";}}
document.querySelectorAll('.item button').forEach(b=>b.onclick=()=>{{r[b.closest('.item').dataset.item]=+b.dataset.v;
 save();paint();}});
document.getElementById('exp').onclick=()=>{{const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,1)],{{type:'application/json'}}));a.download='ratings.json';a.click();}};
paint();
</script></body></html>"""


def human_ratings(ratings_path: Path, key_path: Path) -> dict:
    ratings, key = json.loads(Path(ratings_path).read_text()), json.loads(Path(key_path).read_text())
    missing = set(key) - set(ratings)
    per_method = {m: [] for m in RATED}
    for item, v in ratings.items():
        for m in key[item]["methods"]:
            per_method[m].append(v)
    return {"rated_items": len(ratings), "missing_items": sorted(missing),
            "mean": {m: mean(v) for m, v in per_method.items() if v},
            "distribution": {m: {s: v.count(s) for s in SCALE} for m, v in per_method.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["collect", "bertscore", "sheet", "ratings"])
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--data", default=str(ROOT / "data/processed/dev/test_balanced.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/meaning_eval"))
    ap.add_argument("--sheet-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratings", help="ratings.json exported from the rating sheet")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"

    if "collect" in args.steps:
        rows = collect(Path(args.results), Path(args.data))
        with open(pred_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"collected {len(rows)} examples x {len(ALL)} methods")
    rows = [json.loads(l) for l in open(pred_path)]
    if "bertscore" in args.steps:
        bertscore(rows)
        with open(pred_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary = {"n": len(rows), "model": "roberta-large (bert_score defaults for English), rescaled with baseline",
                   "bertscore_f1": summarize_scores(rows, "bertscore_f1", ALL),
                   "word_f1": summarize_scores(rows, "word_f1", ALL)}
        (out / "bertscore_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: summary[k]["mean"] for k in ("bertscore_f1", "word_f1")}, indent=2))
    if "sheet" in args.steps:
        sheet(rows, out, args.sheet_n, args.seed)
    if "ratings" in args.steps:
        res = human_ratings(Path(args.ratings), out / "rating_key.json")
        (out / "human_summary.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

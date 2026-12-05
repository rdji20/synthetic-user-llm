"""Make a category-balanced evaluation subset from the test split.

In the natural data ~3/4 of next messages are ordinary follow-ups, so averages over the whole test
set mostly describe that one category. The balanced subset draws the same number of examples from
each category (all of them if a category has fewer), so every category weighs the same.

Both sets are reported: the full test split (natural distribution) and this balanced subset.

Usage:
    .venv/bin/python src/make_eval_subset.py --data data/processed/dev --per-category 200
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import config
from categories import CATEGORIES


def balanced_subset(rows, per_category: int, seed: int):
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    rng = random.Random(seed)
    subset, counts = [], {}
    for cat in CATEGORIES:
        pool = sorted(by_cat.get(cat, []), key=lambda r: r["id"])  # order-independent sampling
        take = pool if len(pool) <= per_category else rng.sample(pool, per_category)
        subset += take
        counts[cat] = {"available": len(pool), "taken": len(take)}
    subset.sort(key=lambda r: r["id"])
    return subset, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-category", type=int, default=200)
    args = ap.parse_args()

    data = Path(args.data)
    rows = [json.loads(l) for l in open(data / f"{args.split}.jsonl")]
    subset, counts = balanced_subset(rows, args.per_category, config.SEED)
    out = data / f"{args.split}_balanced.jsonl"
    with open(out, "w") as f:
        for r in subset:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"source": f"{args.split}.jsonl", "per_category": args.per_category, "seed": config.SEED,
              "total": len(subset), "categories": counts}
    (data / f"{args.split}_balanced_stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

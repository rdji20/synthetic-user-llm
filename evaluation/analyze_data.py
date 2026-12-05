"""Describe what the prediction targets in a built dataset look like.

Uses the `category` field written by src/build_data.py (rules in src/categories.py).

Usage:
    .venv/bin/python evaluation/analyze_data.py --data data/processed/dev --parquet "data/raw/wildchat/data/*.parquet"
"""

import argparse
import glob
import json
import re
from collections import Counter
from pathlib import Path

import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--parquet", required=True, help="raw WildChat files, to look up users per conversation")
    args = ap.parse_args()
    data = Path(args.data)

    rows = [json.loads(l) for l in open(data / "train.jsonl")]
    cats = Counter()
    samples = {}
    for r in rows:
        c = r["category"]
        cats[c] += 1
        if len(samples.setdefault(c, [])) < 6 and len(r["target"]) < 160:
            samples[c].append(r["target"])

    turn = Counter(min(r["turn_index"], 12) for r in rows)
    exact_targets = Counter(r["target"].strip().lower() for r in rows).most_common(15)

    # user concentration: how much of the data comes from the heaviest users
    conv_user = {}
    for f in sorted(glob.glob(args.parquet)):
        for b in pq.ParquetFile(f).iter_batches(columns=["conversation_hash", "hashed_ip"]):
            for h, ip in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                conv_user[h] = ip
    per_user = Counter(conv_user[r["conversation_hash"]] for r in rows)
    counts = sorted(per_user.values(), reverse=True)
    n = sum(counts)
    top = lambda k: round(100 * sum(counts[:k]) / n, 1)

    out = {
        "train_examples": len(rows),
        "target_categories_pct": {k: round(100 * v / len(rows), 1) for k, v in cats.most_common()},
        "turn_index_distribution(12=12+)": dict(sorted(turn.items())),
        "most_common_exact_targets": exact_targets,
        "users": len(counts),
        "examples_from_top_1_user_pct": top(1),
        "examples_from_top_10_users_pct": top(10),
        "examples_from_top_1pct_users_pct": top(max(1, len(counts) // 100)),
        "median_examples_per_user": counts[len(counts) // 2],
        "samples": samples,
    }
    path = Path(__file__).resolve().parents[1] / "results" / "data_analysis_dev.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=2, ensure_ascii=False))
    print("\nSAMPLES")
    for k, v in samples.items():
        print(f"\n[{k}]")
        for s in v:
            print("   ", repr(s[:150]))


if __name__ == "__main__":
    main()

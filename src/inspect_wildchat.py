"""Stream a sample of WildChat and report the numbers that decide our data filters.

Read-only: nothing is modified or saved except a JSON summary in results/.

Usage:
    .venv/bin/python src/inspect_wildchat.py --n 20000
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

import config


def pct(a, b):
    return round(100 * a / b, 1) if b else 0.0


def quantiles(xs, qs=(0.5, 0.75, 0.9, 0.95, 0.99)):
    if not xs:
        return {}
    s = sorted(xs)
    return {f"p{int(q * 100)}": s[min(len(s) - 1, int(q * len(s)))] for q in qs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="conversations to stream (all languages)")
    ap.add_argument("--model", default=config.MODELS["dev"], help="tokenizer used for token counts")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset(config.DATASET, split="train", streaming=True)

    seen = 0
    lang = Counter()
    n_msgs = Counter()
    eligible_convs = 0          # English, >= MIN_MESSAGES, no empty messages, alternating roles
    target_lens = []            # token length of every user turn that follows an assistant turn
    hashed_ips = set()
    has_empty = non_alternating = 0
    examples = {}

    for row in ds:
        seen += 1
        if seen > args.n:
            break
        conv = row["conversation"]
        lang[row.get("language")] += 1
        if row.get("language") != config.LANGUAGE:
            continue
        n_msgs[len(conv)] += 1
        if any(not (m.get("content") or "").strip() for m in conv):
            has_empty += 1
            continue
        roles = [m["role"] for m in conv]
        if roles[0] != "user" or any(roles[i] == roles[i + 1] for i in range(len(roles) - 1)):
            non_alternating += 1
            continue
        if len(conv) < config.MIN_MESSAGES:
            continue
        eligible_convs += 1
        hashed_ips.add(row.get("hashed_ip"))
        # every user turn at index >= 2 is a prediction target (it follows an assistant turn)
        for i in range(2, len(conv), 2):
            n = len(tok(conv[i]["content"], add_special_tokens=False)["input_ids"])
            target_lens.append(n)
            if len(examples) < 5 and n <= 40:
                examples[f"conv{seen}_turn{i}"] = {
                    "assistant_before": conv[i - 1]["content"][:200],
                    "user_target": conv[i]["content"],
                }

    english = lang.get(config.LANGUAGE, 0)
    kept_targets = [x for x in target_lens if x <= config.MAX_TARGET_TOKENS]
    summary = {
        "streamed_conversations": min(seen, args.n),
        "top_languages": lang.most_common(6),
        "english_conversations": english,
        "english_pct": pct(english, min(seen, args.n)),
        "english_message_count_distribution": {
            k: n_msgs[k] for k in sorted(n_msgs)[:12]
        },
        "english_with_empty_message": has_empty,
        "english_non_alternating": non_alternating,
        "eligible_conversations(>=%d msgs)" % config.MIN_MESSAGES: eligible_convs,
        "eligible_pct_of_english": pct(eligible_convs, english),
        "distinct_hashed_ips_in_eligible": len(hashed_ips),
        "prediction_targets(user turns after an assistant turn)": len(target_lens),
        "target_token_length_quantiles": quantiles(target_lens),
        "targets_over_%d_tokens_pct" % config.MAX_TARGET_TOKENS: pct(
            len(target_lens) - len(kept_targets), len(target_lens)
        ),
        "targets_kept": len(kept_targets),
        "short_target_examples": examples,
        "tokenizer": args.model,
        "note": "Streaming order follows the dataset files (roughly chronological), not a random sample.",
    }

    out = Path(__file__).resolve().parents[1] / "results" / "wildchat_inspection.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "short_target_examples"}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    import os
    import sys

    main()
    # Breaking out of a streaming dataset leaves background download threads alive, which kept the
    # process hanging after the summary was saved (seen 2026-12-01). Exit hard once output is flushed.
    sys.stdout.flush()
    os._exit(0)

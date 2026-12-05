"""Build Method-1 training examples from WildChat parquet files.

For each qualifying conversation U1 A1 U2 A2 U3 ..., every user turn after an assistant turn becomes
one example: context = everything before it, target = that real user message, unchanged.

Filters (values in config.py): English; no empty messages; roles alternate starting with the user;
at least MIN_MESSAGES messages; exact-duplicate conversations removed; target <= MAX_TARGET_TOKENS;
whole sequence <= MAX_SEQ_TOKENS (oldest user+assistant pairs are dropped to fit); a target already
seen in another conversation is dropped (one copy kept), except short replies ("continue", "thanks").

Not filtered, on purpose: bot/agent traffic and heavy users (kept by decision, 2026-12-05). Language
inside a conversation is recorded, not filtered: each example carries the WildChat language label of
the target and of the answer before it, and stats.json counts the switches.

The split is decided per *user* (hashed_ip), before examples are extracted, so no user appears in
two splits. Output is plain JSONL text; tokenization happens at training time (examples.Encoder).

Usage:
    .venv/bin/python src/build_data.py --input "data/raw/wildchat/data/*.parquet" --out data/processed/dev
"""

import argparse
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

import config
from categories import categorize
from examples import Encoder
from model import build_tokenizer

SPLITS = ("train", "val", "test")


def split_for_user(hashed_ip: str) -> str:
    """Deterministic train/val/test assignment from the user's hashed IP."""
    h = int(hashlib.sha256(f"{config.SEED}:{hashed_ip}".encode()).hexdigest(), 16) % 1000
    tr, va, _ = config.SPLIT_FRACTIONS
    if h < tr * 1000:
        return "train"
    if h < (tr + va) * 1000:
        return "val"
    return "test"


def conversation_key(messages) -> str:
    norm = "\x1e".join(re.sub(r"\s+", " ", m["content"]).strip().lower() for m in messages)
    return hashlib.sha1(norm.encode()).hexdigest()


def normalize_target(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_short_reply(target: str, category: str) -> bool:
    """Short replies ("continue", "thanks", "more please") are never deduplicated across conversations."""
    return category == "short_reply" or len(target.split()) <= config.REPEAT_EXEMPT_MAX_WORDS


def check_conversation(row) -> str | None:
    """Return the reason a conversation is excluded, or None if it qualifies."""
    if row.get("language") != config.LANGUAGE:
        return "not_english"
    conv = row["conversation"]
    if any(not (m.get("content") or "").strip() for m in conv):
        return "empty_message"
    roles = [m["role"] for m in conv]
    if roles[0] != "user" or any(roles[i] == roles[i + 1] for i in range(len(roles) - 1)):
        return "roles_not_alternating"
    if len(conv) < config.MIN_MESSAGES:
        return "too_short"
    return None


def examples_from_conversation(row, enc: Encoder, stats: Counter, seen_targets: dict | None = None):
    """Yield examples from one conversation.

    seen_targets maps a normalized target to the conversation it was first kept from. If given, a
    target already kept from a *different* conversation is dropped. Repeats inside the same
    conversation are kept (they are the exact_repeat category).
    """
    msgs = row["conversation"]
    conv = [{"role": m["role"], "content": m["content"]} for m in msgs]
    langs = [m.get("language") for m in msgs]
    costs = [enc.message_cost(m["role"], m["content"]) for m in conv]
    for i in range(2, len(conv), 2):
        target = conv[i]["content"]
        n_target = len(enc.text(target.strip()))
        if n_target > config.MAX_TARGET_TOKENS:
            stats["example_target_too_long"] += 1
            continue
        start = 0
        # bos + context messages (last one without its eot) + open + target + close + eot
        def total(s):
            return 1 + sum(costs[s:i]) - 1 + n_target + 3
        while total(start) > config.MAX_SEQ_TOKENS and i - start > 2:
            start += 2  # drop the oldest user+assistant pair; context still starts with a user turn
        if total(start) > config.MAX_SEQ_TOKENS:
            stats["example_context_too_long"] += 1
            continue
        context = conv[start:i]
        category = categorize(context, target)
        if seen_targets is not None and not is_short_reply(target, category):
            key = normalize_target(target)
            first = seen_targets.setdefault(key, row["conversation_hash"])
            if first != row["conversation_hash"]:
                stats["example_repeated_target"] += 1
                continue
        if start:
            stats["example_context_truncated"] += 1
        stats["examples"] += 1
        stats[f"category_{category}"] += 1
        # language: analytics only, nothing is filtered on it
        target_lang, answer_lang = langs[i], langs[i - 1]
        switch = target_lang != answer_lang
        stats[f"target_language_{target_lang}"] += 1
        if switch:
            stats["language_switch"] += 1
        yield {
            "id": f"{row['conversation_hash']}-{i}",
            "conversation_hash": row["conversation_hash"],
            "turn_index": i,
            "dropped_messages": start,
            "context": context,
            "target": target,
            "target_tokens": n_target,
            "seq_tokens": total(start),
            # metadata below is for evaluation/analytics only: examples.Encoder never reads it
            "category": category,
            "target_language": target_lang,
            "answer_language": answer_lang,
            "language_switch": switch,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="glob of WildChat parquet files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-conversations", type=int, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(args.input))
    if not files:
        raise SystemExit(f"no files match {args.input}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    enc = Encoder(build_tokenizer(config.MODELS["dev"]))  # Llama 3/3.1/3.2 share the text tokenizer
    stats = Counter()
    users = {s: set() for s in SPLITS}
    seen = set()
    seen_targets = {}
    writers = {s: open(out / f"{s}.jsonl", "w") for s in SPLITS}
    cols = ["conversation_hash", "conversation", "language", "hashed_ip"]

    try:
        done = False
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1000, columns=cols):
                for row in batch.to_pylist():
                    stats["conversations_read"] += 1
                    reason = check_conversation(row)
                    if reason:
                        stats[f"conv_{reason}"] += 1
                    else:
                        key = conversation_key(row["conversation"])
                        if key in seen:
                            stats["conv_duplicate"] += 1
                        else:
                            seen.add(key)
                            stats["conversations_kept"] += 1
                            split = split_for_user(row["hashed_ip"])
                            users[split].add(row["hashed_ip"])
                            n = 0
                            for ex in examples_from_conversation(row, enc, stats, seen_targets):
                                ex["split"] = split
                                writers[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
                                n += 1
                            stats[f"examples_{split}"] += n
                    if args.max_conversations and stats["conversations_read"] >= args.max_conversations:
                        done = True
                        break
                if done:
                    break
            if done:
                break
    finally:
        for w in writers.values():
            w.close()

    overlap = (users["train"] & users["val"]) | (users["train"] & users["test"]) | (users["val"] & users["test"])
    summary = {
        "files": files,
        "config": {k: getattr(config, k) for k in
                   ("LANGUAGE", "MIN_MESSAGES", "MAX_TARGET_TOKENS", "MAX_SEQ_TOKENS",
                    "REPEAT_EXEMPT_MAX_WORDS", "SPLIT_FRACTIONS", "SEED")},
        "counts": dict(sorted(stats.items())),
        "users_per_split": {s: len(u) for s, u in users.items()},
        "users_in_more_than_one_split": len(overlap),
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

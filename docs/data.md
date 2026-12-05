# Training data (WildChat)

What goes into training, how it is built, what it looks like, and its known problems.

## Source

- **Dataset:** [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), ODC-BY license. Real people chatting with GPT-3.5 / GPT-4, 14 parquet files (~3.4 GB).
- **Dev build:** file `train-00000-of-00014.parquet` only (59,857 conversations), built 2026-12-02.

## How an example is made (Method 1)

Every user message that follows an assistant answer becomes one example. The conversation up to that
answer is the context; the real next user message, unchanged, is the target:

```
User: how long does it take to orbit the sun?
Assistant: The time it takes for an object to orbit the sun depends on...<user_synthetic>how long does it take to run in a circle</user_synthetic><|eot_id|>
                                                                         └────────── loss only here ──────────┘
```

- The answer comes from WildChat and is context only (not learned from).
- Message text is encoded with `split_special_tokens=True`, so control strings users pasted (e.g. `<|eot_id|>`) stay plain text.
- Code: `src/build_data.py` (filters, split, examples), `src/examples.py` (token IDs and loss mask). Tests: `tests/test_data.py`.

## Filters

| Filter | Value |
|---|---|
| Language | English (WildChat's per-conversation label) |
| Minimum length | 3 messages (U1, A1, U2) |
| Empty messages | conversation dropped |
| Roles | must alternate, starting with the user |
| Duplicates | exact duplicate conversations removed |
| Target length | ≤ 256 tokens, else example dropped |
| Sequence length | ≤ 2,048 tokens; oldest user+assistant pairs dropped to fit |
| Split | 80 / 10 / 10 by user (`hashed_ip`), decided before extracting examples |

## Dev build: counts

```bash
.venv/bin/python src/build_data.py --input "data/raw/wildchat/data/train-00000-of-00014.parquet" --out data/processed/dev
```

| | |
|---|---|
| Conversations read | 59,857 |
| Not English | 30,223 (50%) |
| Single exchange (too short) | 15,948 |
| Empty message | 480 |
| Exact duplicates | 1 |
| **Conversations kept** | **13,205** |
| **Examples** | **42,209**: train 34,479 / val 3,768 / test 3,962 |
| Dropped: target > 256 tokens | 3,131 |
| Dropped: context too long even after trimming | 665 |
| Trimmed (old turns removed) | 9,598 (23%) |
| Users (train / val / test) | 3,539 / 449 / 462; **0 in more than one split** |
| Sequence length | median 876 tokens, p90 1,911 |
| Target length | median 14 tokens, p90 70 |

Build time ≈ 39 s per file → full dataset ≈ 10 min plus download; roughly 550–600k examples (extrapolated).

## What the target (next user message) looks like

```bash
.venv/bin/python evaluation/analyze_data.py --data data/processed/dev --parquet "data/raw/wildchat/data/*.parquet"
```
Raw output: `results/data_analysis_dev.json` (train split, 34,479 examples).

Each example's next user message gets a category from rules in `src/categories.py` (first match wins).
The rules are approximate. A first version mislabeled obvious cases ("No explanation" as a correction,
"latent-class analysis" as code); those are fixed and kept as regression tests in
`tests/test_categories.py`, but accuracy per category has not been measured yet.

| Category | Rule (short) | Share (train) |
|---|---|---|
| `follow_up` | none of the below | 81.0% |
| `rephrase` | ≥ 60% word overlap with the previous user message | 7.9% |
| `new_topic` | < 10% of its words appear in the previous user message or the answer | 4.8% |
| `exact_repeat` | identical to the previous user message | 2.3% |
| `correction` | "no…", "I meant", "that's wrong", "I said", "actually"… | 2.0% |
| `short_reply` | "more", "continue", "thanks", "ok", "try again"… | 1.1% |
| `code` | ```` ``` ```` or ≥ 2 code-like lines | 0.8% |

Most frequent exact targets: "more please" (139), "more." (86), "more" (66), "go on" (44),
"continue" (43), "try again" (35).

Position in the conversation: 27% of examples are the first follow-up (turn 2), 27% are turn 12 or later.

**Implications**
- About 12% of targets (rephrases, exact repeats, corrections) mark moments where the assistant likely missed what the user wanted: natural cases for the MVP question about prediction errors.
- "more / continue" is frequent enough that a model could learn to always predict it. Evaluation must check that predictions are varied.

## Categories in training and evaluation

- **Training keeps every category** in its natural proportion. Nothing is dropped or reweighted by category.
- **The category is metadata only.** It is stored as `category` on each example, but `examples.Encoder` never reads it, so it is never part of the model's input or loss (checked in `tests/test_categories.py`).
- **Results are reported two ways:** over the whole test split (natural distribution) and per category.
- **Balanced test subset:** because ~81% of targets are `follow_up`, test averages mostly describe that one category. `src/make_eval_subset.py` draws the same number per category (all of them if fewer), seeded and independent of file order:

```bash
.venv/bin/python src/make_eval_subset.py --data data/processed/dev --per-category 200
```

Dev build result (`test_balanced.jsonl`, 830 examples):

| Category | Available in test | Taken |
|---|---|---|
| `follow_up` | 3,222 | 200 |
| `rephrase` | 299 | 200 |
| `new_topic` | 211 | 200 |
| `correction` | 80 | 80 |
| `exact_repeat` | 60 | 60 |
| `short_reply` | 55 | 55 |
| `code` | 35 | 35 |

The small categories fall short of 200 because the dev build uses 1 of 14 files; the full build
should fill all of them.

**Open:** measure label accuracy by hand-checking a sample per category (e.g. 30 each) before
reporting per-category results.

## Known problems (not yet fixed)

| Problem | Evidence | Why it matters | Proposed fix |
|---|---|---|---|
| Automated agent traffic | 72 conversations of agent loops ("System: Added to memory proceed with your plan.", 152 targets); 247 examples where the answer is a JSON command | Not human behavior | Drop conversations with JSON-command answers or "System: …" user messages |
| A few users dominate | Top 1% of users (33) → 24.6% of examples; top user → 2.7%; median user → 3 | Model learns a few people's habits | Cap examples per user (e.g. 50) |
| Spam repeats across conversations | "why do people hate yakkity yak" ×31 in 30 conversations | Exact-duplicate removal misses it | Remove repeated targets across conversations |
| Wrong language inside "English" conversations | 2.7% of targets mostly non-ASCII (Turkish, Chinese) | Language label is per conversation | Check language per message |
| Near-duplicate conversations | Exact dedup found only 1 | Microsoft's UserLM work removed near-duplicates | Fuzzy deduplication before the full build |

None of these fixes rewrites user text; they only drop examples, so the data stays Method 1.

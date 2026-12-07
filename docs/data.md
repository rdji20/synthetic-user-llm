# Training data (WildChat)

What goes into training, how it is built, what it looks like, and its known problems.

## Source

- **Dataset:** [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), ODC-BY license. Real people chatting with GPT-3.5 / GPT-4, 14 parquet files (~3.4 GB).
- **Dev build:** file `train-00000-of-00014.parquet` only (59,857 conversations), first built 2026-12-02, rebuilt 2026-12-05 (the build every 1B result uses).
- **Exact version used:** dataset revision `7d6490e462285cf85d91eabea0f9a954fbddcd1f`; the file's SHA-256 is
  `abec2a13129db8c0e6a2d3a51ff12644873c748205a6fdf6551fbcb34430e51c`. The download command in the README pins this revision.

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
| Repeated targets | a target already kept from another conversation is dropped (one copy kept). Short replies (category `short_reply` or ≤ 5 words, e.g. "continue", "thanks") are never dropped. Repeats inside one conversation are kept (they are `exact_repeat`). |
| Target length | ≤ 256 tokens, else example dropped |
| Sequence length | ≤ 2,048 tokens; oldest user+assistant pairs dropped to fit |
| Split | 80 / 10 / 10 by user (`hashed_ip`), decided before extracting examples |

**Kept on purpose (decided 2026-12-05):**
- **Bot / agent traffic:** not filtered. (Exact copies of its loop messages are still dropped by the repeated-target rule.)
- **Heavy users:** no per-user cap. All data is kept; how broad the data is gets studied later.
- **Language inside a conversation:** not filtered, only recorded (next section).

## Language flag (analytics only)

WildChat labels every message with a language. Each example stores:
- `target_language`: label of the next user message
- `answer_language`: label of the assistant answer before it
- `language_switch`: true if the two differ

The idea: the assistant answered in one language and the user replied in another (e.g. Spanish after
English), which a model that can translate may or may not anticipate. `stats.json` counts
`language_switch` and `target_language_<name>`. Like `category`, these fields never reach the model.

Dev build: **5,230 switches (12.6% of examples)**; 65 target languages; English 37,056, Chinese 749,
Latin 422, Russian 248, French 231.

**Caveat: the label is noisy on short or code-like text.** 3,105 of the 5,230 switches have a target of
≤ 5 words, e.g. "why?" → Welsh, "1" → Afrikaans, "again" → Irish, "my arrays are 23x80x3" → Somali.
Answers that are mostly code also get odd labels (Welsh, Romanian). Real switches are there too
("翻译中文到英文", Spanish grammar questions after English answers), but the raw count overstates them.
A better language detector is needed before reporting switch numbers.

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
| **Examples** | **41,396**: train 33,856 / val 3,680 / test 3,860 |
| Dropped: target > 256 tokens | 3,131 |
| Dropped: context too long even after trimming | 665 |
| Dropped: target repeated from another conversation | 813 |
| Trimmed (old turns removed) | 9,364 (23%) |
| Users (train / val / test) | 3,539 / 449 / 462; **0 in more than one split** |
| Sequence length | median 869 tokens, p90 1,911 |
| Target length | median 14 tokens, p90 68 |

Most-dropped repeated targets: "System: Added to memory proceed with your plan." (agent loop, 60),
"Generate the next chapter of this story…" (50), "thank you, have a good day!" (31; 6 words, just
over the short-reply limit), "why do people hate yakkity yak" (30).

**Other dedup keys considered** (dev build, before length filters, so counts differ slightly from 813):

| Dedup key | Examples dropped | "yakkity yak" (29 extra copies) | "System: Added to memory…" (64) | "thank you, have a good day!" (31) |
|---|---|---|---|---|
| Reply text (used) | 2,029 before the short-reply exemption | removed | removed | removed |
| Assistant answer + reply | 24 | kept | kept | kept |
| Previous user message + answer + reply | 18 | kept | kept | kept |

Keying on answer + reply is the stricter notion of a duplicate: the same reply after a different
answer is a different prediction problem. But ChatGPT almost never writes the same answer twice, so
that key only catches greetings ("hi" after an identical greeting answer) and leaves the spam in.
The reply-text key was kept.

Build time ≈ 39 s per file → full dataset ≈ 10 min plus download; roughly 550–600k examples (extrapolated).

## What the target (next user message) looks like

```bash
.venv/bin/python evaluation/analyze_data.py --data data/processed/dev --parquet "data/raw/wildchat/data/*.parquet"
```
Raw output: `results/data_analysis_dev.json` (train split, 33,856 examples).

Each example's next user message gets a category from rules in `src/categories.py` (first match wins).
The rules are approximate. A first version mislabeled obvious cases ("No explanation" as a correction,
"latent-class analysis" as code); those are fixed and kept as regression tests in
`tests/test_categories.py`, but accuracy per category has not been measured yet.

| Category | Rule (short) | Share (train) |
|---|---|---|
| `follow_up` | none of the below | 80.9% |
| `rephrase` | ≥ 60% word overlap with the previous user message | 8.0% |
| `new_topic` | < 10% of its words appear in the previous user message or the answer | 4.8% |
| `exact_repeat` | identical to the previous user message | 2.2% |
| `correction` | "no…", "I meant", "that's wrong", "I said", "actually"… | 2.0% |
| `short_reply` | "more", "continue", "thanks", "ok", "try again"… | 1.2% |
| `code` | ```` ``` ```` or ≥ 2 code-like lines | 0.8% |

Most frequent exact targets: "more please" (139), "more." (86), "more" (66), "go on" (44),
"continue" (43), "try again" (35).

Position in the conversation: 26% of examples are the first follow-up (turn 2), 27% are turn 12 or later.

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

Dev build result (`test_balanced.jsonl`, 826 examples):

| Category | Available in test | Taken |
|---|---|---|
| `follow_up` | 3,134 | 200 |
| `rephrase` | 290 | 200 |
| `new_topic` | 210 | 200 |
| `correction` | 80 | 80 |
| `exact_repeat` | 57 | 57 |
| `short_reply` | 55 | 55 |
| `code` | 34 | 34 |

The small categories fall short of 200 because the dev build uses 1 of 14 files; the full build
should fill all of them.

**Open:** measure label accuracy by hand-checking a sample per category (e.g. 30 each) before
reporting per-category results.

## Known problems

| Problem | Evidence | Status |
|---|---|---|
| Automated agent traffic | 72 conversations of agent loops ("System: Added to memory proceed with your plan."); 247 examples where the answer is a JSON command | **Kept by decision.** The repeated-target rule drops 68 exact copies of the loop messages ("System: Added to memory…", "System: Written to file…"). |
| A few users dominate | Top 1% of users (33) → 24.8% of train examples; top user → 2.7%; median user → 3 | **Kept by decision** (no per-user cap); breadth studied later |
| Spam repeats across conversations | "why do people hate yakkity yak" ×31 in 30 conversations | **Fixed:** repeated targets kept once (813 dropped) |
| Language inside "English" conversations | Label is per conversation; per-message labels disagree in 12.6% of examples | **Recorded, not filtered** (`language_switch`); label noisy, needs a better detector |
| Near-duplicate conversations | Exact dedup found only 1 | Open: fuzzy deduplication before the full build |

None of these rules rewrites user text; they only drop examples, so the data stays Method 1.

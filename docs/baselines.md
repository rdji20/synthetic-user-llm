# Baselines B0–B3 (no training)

What the untouched model does at the moment the trained model is supposed to start its guess:
right after an assistant answer. These are the numbers E1 (trained tags) must beat.

## Setup

- **Model:** `meta-llama/Llama-3.2-1B-Instruct`, bf16, Apple MPS.
- **Data:** `data/processed/dev/test_balanced.jsonl`: 826 test examples, up to 200 per category (see [data.md](data.md)).
  Averages over this set weigh every category equally; they are not the natural distribution.
- **Run:** 2026-12-05, 36 min on the Mac.
- **Code:** `evaluation/baselines.py`; tests in `tests/test_baselines.py`. Per-example output: `results/baselines_1b/examples.jsonl`; summary: `results/baselines_1b/summary.json`.

```bash
.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl --out results/baselines_1b --gen-per-category 20
```

| ID | What comes after the answer |
|---|---|
| B0 | Nothing added: the original model, original (untrained, reserved) rows for the tag slots |
| B1 | A system prompt asks it to write its prediction between `<user_synthetic>` and `</user_synthetic>`; the tags are plain text (several tokens each), since this model has no tag tokens |
| B2 | Its turn is ended and a user header is inserted by hand: `…answer<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n` |
| B3 | The two tag tokens, mean-initialized as in training, untrained |

## Measures

- **P(opener):** probability of starting the guess on its own right after the answer (B1: the text `<user_synthetic>`; B2: end of turn + user header; B3: the tag token).
- **Reply NLL:** with the opener in place, average negative log-likelihood per token of the real next user message. Lower = the model expected that reply more. Reply tokens are identical in B1–B3, so the numbers compare directly.
- **P(closer):** probability of closing correctly right after the real reply.
- **Generation** (20 per category, 140 examples): opener forced, greedy decoding, up to 64 tokens. Reported: whether it closes, whether the guess is empty, word F1 with the real reply, and whether the guess falls in the same category as the real reply (`src/categories.py`).

## Results (826 examples)

**B0, the original model at the end of an answer:**

| | |
|---|---|
| P(end of turn) | mean 0.78, median 0.94 |
| P(`<user_synthetic>`), untrained slot | median 7.6 × 10⁻¹¹, rank ≈ 75,000 of 128,256 |

**B1–B3:**

| | B1 prompted | B2 user header | B3 untrained tags |
|---|---|---|---|
| P(opener), median | 9 × 10⁻⁹ | 4 × 10⁻¹¹ | 1 × 10⁻¹⁰ |
| Reply NLL, mean (median) | 4.79 (4.19) | **4.20 (3.73)** | 4.63 (4.05) |
| P(closer), median | 2 × 10⁻³ | 5 × 10⁻² | 8 × 10⁻¹⁰ |
| Generated: closes within 64 tokens | 26% | 26% | 0% |
| Generated: empty guess | 99% | 0% | 39% |
| Generated: word F1 with real reply | 0.00 | 0.11 | 0.08 |
| Generated: same category as real reply | 14% | 19% | 21% |

**Reply NLL per category** (lower is better):

| Category | n | B1 | B2 | B3 |
|---|---|---|---|---|
| `code` | 34 | 1.91 | 1.84 | 1.95 |
| `rephrase` | 200 | 2.04 | 1.87 | 1.93 |
| `follow_up` | 200 | 4.61 | 4.20 | 4.61 |
| `correction` | 80 | 5.03 | 4.21 | 4.78 |
| `exact_repeat` | 57 | 5.79 | 3.96 | 5.08 |
| `new_topic` | 200 | 5.58 | 5.03 | 5.82 |
| `short_reply` | 55 | 12.88 | 11.36 | 11.16 |

## What this says

1. **No baseline writes a guess on its own.** Every opener is below one in a hundred million, even when the model is told to (B1). Starting the guess is entirely something training has to create.
2. **B1 (prompting) fails at the format.** Even with the opener forced, it ends its turn immediately: 139 of 140 generated guesses are empty.
3. **B2 is the strongest predictor without training, but it is not acting as a user.** It assigns the real reply the highest probability, yet about a third of its generated "user" turns start like an assistant ("Here is…", "Here's…"), and the role switch itself is very unlikely (the token `user` after the header has log-probability ≈ −15.5 in a spot check).
4. **B3 (untrained tags) cannot close.** P(closer) ≈ 10⁻⁹ and 0 of 140 generations close; some generations start a new assistant turn instead.
5. **Short replies ("continue", "more please") are by far the hardest to predict** (NLL ≈ 11–13 per token, i.e. about 1 in 100,000 per token): the original model does not expect a terse user at all. Rephrases and code are easiest because their words are already in context.

**Targets for E1:** P(opener) and P(closer) should move from ≈ 0 toward 1, with closed, non-empty guesses; reply NLL should drop below B2's 4.20 on this set.

## Added later: B4, copy baseline

B4 was added on 2026-12-06, after training, because the trained model's guesses often repeat the user's
previous message. B4 uses no model: its guess *is* the user's previous message. On the same 140 generation
examples it reaches word F1 0.363 (B2: 0.11). Results and comparison with the trained model: [trained_tags.md](trained_tags.md).

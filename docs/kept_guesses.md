# Kept guesses: should old guesses stay in the context?

After every answer the trained model writes `<user_synthetic> guess </user_synthetic>`. The next turn can
either **drop** the guess (context = real messages only, as in training and `scripts/chat.py`) or **keep**
it after the answer it followed. This tests both, with no retraining.

**Result: keep makes guessing worse.** The model does not stop copying; it stops copying the user's last
message and copies its own earlier guess instead (83% of the time). Old guesses stay dropped.

## Setup

- **Model:** `meta-llama/Llama-3.2-1B-Instruct`, bf16, Apple MPS, trained rows `checkpoints/1b-full/rows.pt`.
- **Data:** 50 conversations from `data/processed/dev/test.jsonl` (held out per user, see [data.md](data.md)),
  drawn with seed 0 from the 206 that have 4 consecutive predicted user turns, no dropped messages and
  ≤ 1,500 tokens. Each gives `u1 a1 u2 a2 u3 a3 u4 a4 → u5`: 4 guess positions (after a1, a2, a3, a4).
- **Run:** 2026-12-05, 521 s on the Mac.
- **Code:** `evaluation/keep_guesses.py`. Per-conversation output: `results/keep_guesses_1b/examples.jsonl`;
  summary: `results/keep_guesses_1b/summary.json`.

```bash
.venv/bin/python evaluation/keep_guesses.py --n 50 --out results/keep_guesses_1b
```

| Version | Context at position k |
|---|---|
| A, drop | real u1…uk and a1…ak only (current behaviour) |
| B, keep | the same real messages, plus each earlier B-guess kept exactly as generated: `…a_j<user_synthetic> guess </user_synthetic><\|eot_id\|>` |

All user and assistant messages are the real WildChat ones in both versions; only the kept guesses differ.
At position 1 nothing has been kept yet, so A and B must agree. They did in all 50 (the check that the script is right).

## Measures

- **Word F1:** greedy guess (up to 64 tokens) against the real next user message.
- **Reply NLL:** after `<user_synthetic>`, mean negative log-likelihood per token of the real next user message (lower = expected it more). Less noisy than F1.
- **Copies previous user message:** word F1(guess, the user message just before) ≥ 0.8.
- **Copies own previous guess:** word F1(guess, this version's guess at the previous position) ≥ 0.8. In A the old guess is not in the context, so A's value is the control: how often consecutive guesses look alike anyway.
- **Assistant answer NLL:** mean NLL per token of the real assistant answer a_k. Do kept guesses disturb the answers the user sees?
- **Stops after closing:** writes `</user_synthetic><|eot_id|>`, as in E1.

Positions 2–4 are averaged per conversation; B − A comes with a 95% bootstrap interval over the 50 conversations.

## Results (positions 2–4, 50 conversations)

| | A drop | B keep | B − A | 95% interval |
|---|---|---|---|---|
| Word F1 with real next message | 0.255 | 0.214 | **−0.042** | −0.071 to −0.016 |
| Reply NLL | 2.87 | 2.98 | **+0.11** | +0.07 to +0.16 |
| Copies previous user message | 46% | 18% | −28 pts | −39 to −18 |
| Copies own previous guess | 29% | **83%** | **+54 pts** | +43 to +65 |
| Assistant answer NLL | 1.59 | 1.45 | −0.14 | −0.17 to −0.11 |
| Opens a guess | 100% | 99% | −0.7 pts | −2 to 0 |
| Stops after closing | 84% | 79% | −5 pts | −13 to +1 |
| Context length (tokens) | 582 | 637 | +55 | +44 to +67 |

**Per position** (position 1 is shared):

| Position | F1 A | F1 B | Reply NLL A | Reply NLL B | Copies prev. user A | Copies prev. user B |
|---|---|---|---|---|---|---|
| 1 | 0.258 | 0.258 | 3.39 | 3.39 | 64% | 64% |
| 2 | 0.275 | 0.257 | 2.63 | 2.67 | 48% | 20% |
| 3 | 0.275 | 0.217 | 2.95 | 3.04 | 42% | 16% |
| 4 | 0.216 | 0.167 | 3.03 | 3.24 | 48% | 18% |

The gap grows with every kept guess: each one is one more thing to repeat.

## What the copying looks like

Conversation `93cfc190` (naming a Twitter account for "The Spiritual Cat"):

| Pos. | Real next user message | A, drop | B, keep |
|---|---|---|---|
| 1 | 100 alternatives please | the name of your brand is "The Spiritual Cat" can you name your twitter account… | (same as A) |
| 2 | give 10 alternatives, with the words "spiritual" and "cat"… | 100 alternatives Twitter username ideas for "The Spiritual Cat" | the name of your brand is "The Spiritual Cat" can you name your twitter account… |
| 3 | how about : BoddhiCattva | 100 alternatives, with the words "spiritual" and "cat"… | the name of your brand is "The Spiritual Cat" can you name your twitter account… |
| 4 | Would that be offensive ? | how about : The Whisker Wisdom | the name of your brand is "The Spiritual Cat" can you name your twitter account… |

- **A** is one step behind: each guess is roughly the user's previous message.
- **B** is stuck on its first guess and repeats it word for word.

The same pattern shows in conversations `c6cf797a` (B repeats "give me interesting story about the Holocaust"
at positions 2–4) and `a7e4fa5f` (B repeats one economics quiz question four times).

## Conclusions

1. **Drop old guesses.** This was the existing choice. Now it is measured, not just "matches training".
2. **Kept guesses do not disturb the assistant's answers:** the real answers become slightly *more* expected (−0.14 NLL). Not explained here, and it shows only that answers are not harmed, not that they improve.
3. **Copying is the model's main failure, not a side effect of what is in the context.** It copies the nearest similar text: the user's last message when guesses are dropped, its own last guess when they are kept. A likely mechanism (not tested): attention heads that find an earlier occurrence of a token and copy what followed it (induction heads); in B the context already contains `<user_synthetic>` followed by a sentence.
   This is what must improve before the 8B run.

## Limits

1B only; 50 conversations; greedy guesses only; one seed for the conversation sample; "copy" is a word-F1 ≥ 0.8 threshold.

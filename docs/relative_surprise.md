# Relative surprise: is the real reply more surprising than the model's own guess?

Surprise at the real next user message (the average −log chance per token, as everywhere in this project)
mixes two things: how unexpected the reply is, and how predictable that kind of message is at all. Relative
surprise subtracts a reference: the model's surprise at **its own guess**, in the same place, with the same
context and the same trained tags.

- **Surprise at the real reply**: as in the earlier evaluations (recomputed here; identical to the saved numbers).
- **Surprise at its own greedy guess**: the guess regenerated and scored on its exact tokens.
- **Relative surprise** = surprise at the real reply − surprise at the own guess. 0 means the real reply was as expected as the guess.
- **Relative surprise against sampled guesses**: the same, but the reference is the average over the 5 sampled guesses saved earlier (temperature 1.0, top-p 0.95). A greedy guess is the model's most likely text, so it is a floor and makes relative surprise positive almost by construction; sampled guesses remove most of that bias.

Data: the 140 test examples with saved guesses (139 on the 1B; one 1B guess is empty).

```bash
.venv/bin/python evaluation/relative_surprise.py --rows checkpoints/1b-full/rows.pt \
    --examples results/e1_sampled_1b/examples.jsonl --out results/relative_surprise_1b      # Mac, 10 min
.venv/bin/python evaluation/relative_surprise.py --model meta-llama/Meta-Llama-3-8B-Instruct \
    --rows checkpoints/8b-full/rows.pt --examples results/e1_sampled_8b/examples.jsonl \
    --out results/relative_surprise_8b                                                       # RunPod A40, 6 min, 2026-12-10
```

**Checks (both models):** every greedy guess regenerated exactly as saved; surprise at the real reply matches the
saved numbers exactly.

## Results

| | 1B | 8B |
|---|---|---|
| Surprise at the real reply | 2.60 (1 in 13 per token) | 2.16 (1 in 9) |
| Surprise at its own greedy guess | 0.52 (1 in 1.7) | 0.52 (1 in 1.7) |
| Relative surprise | 2.08 (1.77 to 2.41); positive in 84% | 1.63 (1.38 to 1.90); positive in 82% |
| Relative surprise against sampled guesses | 0.84 (0.55 to 1.15); positive in 65% | 0.55 (0.31 to 0.80); positive in 55% |
| Rank agreement: own-guess surprise with real-reply surprise | 0.17 | 0.28 |
| Rank agreement: relative surprise with real-reply surprise | 0.96 | 0.95 |

(Ranges are bootstrap 95% intervals. Rank agreement is Spearman's correlation: 1 = same order, 0 = unrelated.)

**Per category** (surprise at real reply / at own guess / relative / relative against samples):

| Category | 1B | 8B |
|---|---|---|
| exact_repeat | 0.61 / 0.36 / 0.25 / −0.47 | 0.41 / 0.47 / −0.06 / −0.74 |
| rephrase | 0.97 / 0.33 / 0.64 / −0.69 | 0.83 / 0.37 / 0.45 / −0.65 |
| code | 1.73 / 0.47 / 1.26 / +0.27 | 1.40 / 0.32 / 1.08 / +0.04 |
| correction | 3.01 / 0.70 / 2.32 / +0.98 | 2.58 / 0.77 / 1.81 / +0.76 |
| follow_up | 3.19 / 0.53 / 2.66 / +1.31 | 2.90 / 0.51 / 2.39 / +1.20 |
| new_topic | 4.09 / 0.54 / 3.55 / +2.07 | 3.62 / 0.54 / 3.08 / +1.77 |
| short_reply | 4.51 / 0.68 / 3.83 / +2.32 | 3.37 / 0.68 / 2.68 / +1.43 |

## Reading

1. **The model is about equally sure of its own guess everywhere** (0.3–0.8 in every category, on both sizes), and that certainty barely follows how predictable the real reply turns out to be (rank agreement 0.17 and 0.28).
2. **So relative surprise is essentially surprise at the real reply minus a constant** (rank agreement 0.95–0.96) and gives the same category order. It adds almost nothing beyond plain surprise, on the 1B or the 8B.
3. **The greedy bias is visible:** against the greedy guess the real reply is "more surprising" in 82–84% of examples; against sampled guesses only in 55–65%. Where users repeat or rephrase themselves, the real reply is *less* surprising than the model's own typical guess.
4. The 8B is less surprised by real replies than the 1B (2.16 vs 2.60) with the same certainty in its own guesses, so its relative surprise is smaller; the pattern is otherwise the same.

## Limits

- One reference per example (the greedy guess) or five (samples); a reference from more samples would be steadier.
- The categories are a property of the data selection, not something the model knows; no misunderstanding labels exist for these WildChat examples.

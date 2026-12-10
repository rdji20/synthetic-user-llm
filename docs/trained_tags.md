# Does training only the two tag rows make the model guess on its own? Trained tags (E1)

Experiment 2. Only the two embedding rows for `<user_synthetic>` (id 128100) and `</user_synthetic>` (id 128101)
are trained (4,096 numbers out of 1.24 billion); everything else in Llama 3.2 1B stays frozen. Then the
model is run on the same test set as the baselines ([baselines.md](baselines.md)) with nothing forced: does it
open the tag after its answer, write a guess, close the tag and stop?

**Result: yes, it learned the behaviour.** After an answer it opens the tag 99% of the time and closes and
stops 84% of the time, and it expects the real next user message far more than any baseline (reply NLL 2.69 vs
B2's 4.20). **But the guesses are weak:** half of them (72 of 140) copy the user's previous message, and
simply copying the previous message beats the model's guesses on word F1 (0.363 vs 0.278).

## Training

- **Model:** `meta-llama/Llama-3.2-1B-Instruct`. Tied embeddings, so only `embed_tokens` is targeted (PEFT `TrainableTokensConfig`); trainable parameters checked = 4,096.
- **Data:** `data/processed/dev/train.jsonl`, 33,856 examples; validation 500 examples from `val.jsonl` (see [data.md](data.md)). Loss only on `<user_synthetic> … </user_synthetic><|eot_id|>` (labels −100 elsewhere).
- **Settings:** 1 epoch = 4,232 steps, batch 8, AdamW lr 1e-3, 5% warmup then cosine, gradient clipping 1.0, gradient checkpointing, seed 0.
- **Where:** RunPod, 1× NVIDIA A40 48 GB, torch 2.15.0+cu132 (versions in `requirements.txt`), 2026-12-05, 61 minutes of training (pod terminated afterwards).
- **Output:** `checkpoints/1b-full/rows.pt` = best validation loss (step 4,000), 16 KB; `rows_last.pt` = step 4,232; `log.jsonl` = training log; `config.json` = settings.
- **Code:** `src/train.py`, `src/model.py`, `src/examples.py`; the full remote run is `scripts/remote/run_1b.sh`.

```bash
.venv/bin/python src/train.py --data data/processed/dev --out checkpoints/1b-full --batch-size 8 --eval-every 200 --grad-checkpointing
```

**Validation during training** (500 examples; P(open) = probability of `<user_synthetic>` right after the answer,
P(close) = probability of `</user_synthetic>` right after the real reply):

| Step                    | Loss  | P(open)    | P(close) | Reply NLL |
| ----------------------- | ----- | ---------- | -------- | --------- |
| 0                       | 4.457 | 2.6 × 10⁻⁹ | ≈ 0      | 3.201     |
| 200                     | 2.144 | 0.841      | 0.664    | 2.421     |
| 400                     | 2.075 | 0.946      | 0.428    | 2.331     |
| 1,000                   | 2.037 | 0.974      | 0.548    | 2.296     |
| 2,000                   | 2.024 | 0.983      | 0.631    | 2.303     |
| 3,000                   | 2.013 | 0.983      | 0.570    | 2.282     |
| 4,000 (best, `rows.pt`) | 2.009 | 0.985      | 0.556    | 2.276     |
| 4,232 (end)             | 2.009 | 0.985      | 0.549    | 2.276     |

Almost everything is learned in the first 200 steps (5% of the epoch). After that the loss improves only
slowly, and P(close) plateaus around 0.55 and moves up and down between evaluations.

## Evaluation (E1)

- **Data:** `data/processed/dev/test_balanced.jsonl`, 826 test examples (held out per user), the same set as B0–B3.
- **Run:** on the pod right after training, 112 s.
- **Output:** `results/e1_1b/summary.json`, `results/e1_1b/examples.jsonl`, log `results/e1_1b/run_1b.log`.
- **Measures:** as in [baselines.md](baselines.md). The one difference: generation is **not forced**. The model continues from the end of the answer on its own, greedy, up to 67 tokens (20 per category, 140 in all).
- **Copy baseline (B4):** use the user's previous message as the guess. No model involved. Added by Claude
  after reading the E1 guesses, because many of them repeat that message: a guesser is only worth having if it
  beats simply copying it. Computed on the same 140 examples as E1's generated guesses; now condition B4 in
  `evaluation/baselines.py`, output in `results/copy_baseline_1b/` (runs in seconds):
  `.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl --out results/copy_baseline_1b --conditions B4`
- **Copies previous user message:** word F1(guess, the user's previous message) ≥ 0.8 (`COPY_F1` in
  `evaluation/baselines.py`, reported as `gen_copies_prev_user_pct`). The GPU run predates this field, so its
  72 of 140 was computed from `results/e1_1b/examples.jsonl` with the same function; the Mac rerun below
  reports it directly and also gets 72 of 140 (51.4%).

```bash
.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl \
    --out results/e1_1b --conditions E1 --rows checkpoints/1b-full/rows.pt
```

## Results (826 examples)

|                                         | B2 user header (best baseline) | B3 untrained tags | **E1 trained tags**    | B4 copy baseline |
| --------------------------------------- | ------------------------------ | ----------------- | ---------------------- | ---------------- |
| P(opener), median                       | 4 × 10⁻¹¹                      | 1 × 10⁻¹⁰         | **≈ 1.0** (mean 0.991) | –                |
| Reply NLL, mean (median)                | 4.20 (3.73)                    | 4.63 (4.05)       | **2.69 (2.56)**        | –                |
| P(closer), median                       | 5 × 10⁻²                       | 8 × 10⁻¹⁰         | **0.68** (mean 0.60)   | –                |
| Generated: opens on its own             | (forced)                       | (forced)          | **99%**                | –                |
| Generated: closes and stops             | 26% closes                     | 0%                | **84%**                | –                |
| Generated: empty guess                  | 0%                             | 39%               | 1%                     | –                |
| Generated: word F1 with real reply      | 0.11                           | 0.08              | 0.28                   | **0.36**         |
| Generated: same category as real reply  | 19%                            | 21%               | 19%                    | –                |
| Generated: copies previous user message | –                              | –                 | **72 of 140 (51%)**    | (all)            |

The targets set in [baselines.md](baselines.md) are met: opener and closer moved from ≈ 0 to near 1 and 0.68,
guesses are closed and non-empty, and reply NLL fell below B2's 4.20. Word F1 does not beat the copy baseline.

**Per category** (reply NLL on all 826; generation on 20 per category):

| Category       | Reply NLL B2 | Reply NLL E1 | F1 E1 | F1 B4 copy | E1 copies prev. message | Closes and stops |
| -------------- | ------------ | ------------ | ----- | ---------- | ----------------------- | ---------------- |
| `exact_repeat` | 3.96         | 0.54         | 0.73  | 1.00       | 13 / 20                 | 90%              |
| `rephrase`     | 1.87         | 1.00         | 0.57  | 0.88       | 11 / 20                 | 65%              |
| `code`         | 1.84         | 1.67         | 0.14  | 0.23       | 9 / 20                  | 75%              |
| `follow_up`    | 4.21         | 3.19         | 0.15  | 0.17       | 11 / 20                 | 90%              |
| `correction`   | 4.21         | 3.31         | 0.17  | 0.19       | 8 / 20                  | 95%              |
| `new_topic`    | 5.03         | 3.94         | 0.03  | 0.02       | 12 / 20                 | 75%              |
| `short_reply`  | 11.36        | 4.36         | 0.16  | 0.05       | 8 / 20                  | 95%              |

- Reply NLL improves in every category. The biggest gains are where B2 was worst (`short_reply` 11.4 → 4.4, `exact_repeat` 4.0 → 0.5).
- The copy baseline wins on `exact_repeat` and `rephrase`, where the real next message really is close to the previous one. E1 clearly beats it only on `short_reply` (0.16 vs 0.05); `new_topic` is a tie near zero (0.03 vs 0.02).
- E1 copies even where copying is wrong: 12 of 20 `new_topic` guesses repeat the previous message.

## What the copying looks like

| Category             | User's previous message                                                   | E1 guess                                                                  | Real next message                                                               |
| -------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `follow_up`          | Add remove aura when card with this aura removed from board               | Add remove aura when card with this aura removed from board               | Give me examples of cards in game experience.                                   |
| `new_topic`          | The Earth's inner core is made mostly of **\_\_\_\_**.                    | The Earth's inner core is made mostly of **\_\_\_\_**.                    | Where are convergent boundaries located                                         |
| `follow_up`          | How would an art curriculum embody the above principles methodologically? | How would an art curriculum embody the above principles methodologically? | How could the aims and goals of such an art curriculum be stated and explained? |
| `short_reply` (good) | give a reviewing inspiring headline for these ads.                        | give me more options.                                                     | give me more.                                                                   |

The threshold matters only a little: with F1 ≥ 0.5 it is 92 of 140, with ≥ 0.9 it is 65 of 140.

## Reproduction on a different machine

E1 was run again from `rows.pt` on the Mac (Apple MPS) instead of the A40, on the same 826 examples, together with
the sampled guesses below. 2026-12-06, 1,250 s. Output: `results/e1_sampled_1b/`, log `results/e1_sampled_1b.log`.

```bash
.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl \
    --out results/e1_sampled_1b --conditions E1,B4 --rows checkpoints/1b-full/rows.pt --samples 5
```

|                                         | GPU (A40), 2026-12-05 | Mac (MPS), 2026-12-06 |
| --------------------------------------- | --------------------- | --------------------- |
| P(opener), mean                         | 0.9911                | 0.9910                |
| Reply NLL, mean (median)                | 2.686 (2.562)         | 2.686 (2.570)         |
| P(closer), mean (median)                | 0.599 (0.680)         | 0.599 (0.684)         |
| Generated: opens on its own             | 99.3%                 | 99.3%                 |
| Generated: closes and stops             | 83.6%                 | 84.3%                 |
| Generated: word F1 with real reply      | 0.278                 | 0.269                 |
| Generated: copies previous user message | 72 of 140             | 72 of 140             |
| B4 copy baseline F1                     | 0.363                 | 0.363                 |

The results reproduce. 132 of the 140 greedy guesses are word-for-word identical; the other 8 diverge, most likely
because bf16 arithmetic differs slightly between the two machines and flips a near-tie between two tokens (not
checked token by token). Per example,
reply NLL differs by 0.010 on average (at most 0.14). No conclusion changes.

## Sampled guesses instead of greedy

Same run: for each of the 140 generation examples, 5 guesses sampled from the end of the answer with nothing
forced (temperature 1.0, top_p 0.95, seed 0), 700 in all, next to the greedy guess.

|                                                                             | Greedy (1 per example) | Sampled (5 per example) | B4 copy |
| --------------------------------------------------------------------------- | ---------------------- | ----------------------- | ------- |
| Opens on its own                                                            | 99.3%                  | 99.4%                   | –       |
| Closes and stops                                                            | 84.3%                  | 86.4%                   | –       |
| Copies previous user message                                                | 51%                    | **13%**                 | 100%    |
| Word F1 with real reply (mean of all guesses)                               | 0.269                  | **0.187**               | 0.363   |
| Best of the 5 samples, picked with the real reply (upper bound, not usable) | –                      | 0.336                   | –       |
| Different guesses among the 5                                               | –                      | 4.8                     | –       |

Per category (word F1; copy rate):

| Category       | F1 greedy | F1 sampled | Best of 5 | F1 B4 copy | Copies, greedy | Copies, sampled |
| -------------- | --------- | ---------- | --------- | ---------- | -------------- | --------------- |
| `exact_repeat` | 0.71      | 0.51       | 0.78      | 1.00       | 65%            | 40%             |
| `rephrase`     | 0.57      | 0.32       | 0.58      | 0.88       | 55%            | 16%             |
| `code`         | 0.14      | 0.13       | 0.25      | 0.23       | 45%            | 12%             |
| `follow_up`    | 0.15      | 0.12       | 0.22      | 0.17       | 55%            | 6%              |
| `correction`   | 0.17      | 0.13       | 0.27      | 0.19       | 40%            | 7%              |
| `new_topic`    | 0.03      | 0.03       | 0.07      | 0.02       | 60%            | 5%              |
| `short_reply`  | 0.11      | 0.07       | 0.20      | 0.05       | 40%            | 8%              |

- Sampling keeps the behaviour: the model still opens, writes and stops on its own (86% stop cleanly).
- Sampling mostly removes the copying (51% → 13%), and the 5 guesses are almost always different from each other.
- But a single sampled guess is further from the real message than the greedy one (F1 0.19 vs 0.27). Much of
  greedy's F1 came from copying, which pays off on `exact_repeat` and `rephrase`.
- The set of 5 contains a closer guess than copying in `follow_up`, `correction`, `code`, `new_topic` and
  `short_reply`, the categories where copying is wrong. That best-of-5 uses the real reply to pick, so it is
  only an upper bound, not a guesser.

## Conclusions

1. **Two trained rows are enough to teach the behaviour.** The model opens the tag by itself, writes a non-empty guess, and closes and stops most of the time. No baseline could do any of this.
2. **The model expects real user messages much better** than any baseline (reply NLL 2.69 vs 4.20), in every category.
3. **Its own greedy guesses are not good yet.** Half copy the previous user message, and the copy baseline beats them on word F1. This is the main problem before the 8B run.
4. **Closing is the weaker half:** P(close) plateaued around 0.55 on validation; 16% of generated guesses do not stop cleanly.
5. Old guesses must be dropped from later turns. Keeping them makes the model copy its own first guess: [kept_guesses.md](kept_guesses.md).
6. **The results reproduce** on different hardware (A40 vs Mac): same rates, 132 of 140 identical greedy guesses.
7. **Sampling trades copying for distance:** sampled guesses rarely copy (13%) and differ from each other, but
   each one is further from the real message (F1 0.19 vs 0.27 greedy).

## Limits

1B only; one training run, one seed; generation on 140 examples (20 per category), so the guess numbers are
noisy; sampling tried at one setting only (temperature 1.0, top_p 0.95, 5 samples); "copy" is a word-F1 ≥ 0.8
threshold; word F1 only counts shared words, not meaning; the balanced set weighs every category equally, not as
in real conversations.

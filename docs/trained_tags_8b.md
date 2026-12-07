# Trained tags on Llama 3 8B: does the larger model anticipate better?

Experiment 4. The same method as the 1B ([trained_tags.md](trained_tags.md)) on the main model,
`meta-llama/Meta-Llama-3-8B-Instruct`: only the two tag rows are trained, everything else is frozen. Then the
same evaluations as for the 1B: baselines B0–B3, E1 greedy + 5 samples, the B4 copy baseline, and kept vs
dropped guesses. Training objective, data, settings and test set are unchanged; only the model differs.

**Result: the 8B anticipates better, but not by much, and the same problems remain.** It opens the tag
every time, fits the real next message better (reply NLL 2.32 vs 1B 2.69) and its greedy guesses are closer
to the real message (word F1 0.323 vs 0.269, difference +0.054, CI +0.006 to +0.104). It still copies the
user's previous message in 45% of guesses (1B: 51%), and overall copying still scores higher than its
guesses (0.363 vs 0.323; difference −0.040, CI −0.088 to +0.007, so not a clear difference either way).
When it does not copy, its guesses are much better than the 1B's (F1 0.235 vs 0.129).

## Training

- **Model:** `meta-llama/Meta-Llama-3-8B-Instruct`. Untied embeddings, so both `embed_tokens` and `lm_head` rows of the two tags are trained (PEFT `TrainableTokensConfig`); trainable parameters checked = **16,384** (2 tokens × 4,096 × input + output).
- **Data and settings:** identical to the 1B: 33,856 training examples, 500 validation, 1 epoch = 4,232 steps, batch 8, AdamW lr 1e-3, 5% warmup then cosine, gradient clipping 1.0, gradient checkpointing, seed 0.
- **Where:** RunPod, 1× NVIDIA A40 48 GB (CA-MTL-1), torch 2.15.0+cu132, 2026-12-07. Training 6.4 hours (23,085 s, ~4.5 s per step, 28 GB of GPU memory). Pod terminated afterwards.
- **Output:** `checkpoints/8b-full/rows.pt` = best validation loss, which was the last step (4,232), 66 KB; `log.jsonl`, `config.json`.
- **Code:** `scripts/remote/run_8b.sh` runs everything below on the GPU machine (the 8B does not fit the 18 GB Mac).

**Validation during training** (500 examples; definitions as in [trained_tags.md](trained_tags.md)):

| Step | Minutes | Loss | P(open) | P(close) | Reply NLL |
|---|---|---|---|---|---|
| 0 | 1 | 5.445 | 0.0000 | 0.000 | 4.010 |
| 200 | 19 | 1.832 | 0.9867 | 0.431 | 2.042 |
| 400 | 36 | 1.806 | 0.9994 | 0.654 | 2.053 |
| 1,000 | 90 | 1.791 | 1.0000 | 0.585 | 2.016 |
| 2,000 | 179 | 1.772 | 1.0000 | 0.701 | 2.025 |
| 3,000 | 271 | 1.755 | 1.0000 | 0.616 | 1.995 |
| 4,232 (best) | 385 | 1.753 | 1.0000 | 0.604 | 1.992 |

1B at its best step: loss 2.009, P(open) 0.985, P(close) 0.549, reply NLL 2.276. As with the 1B, almost all
learning happens in the first 200 steps; P(close) stays the weakest part and moves around between checks.

## Evaluation

Same files, subsets and measures as the 1B: all 826 examples of `test_balanced.jsonl` for the scored
measures, the same 140 examples (20 per category) for generated guesses, max 64 new tokens, sampling at
temperature 1.0, top-p 0.95, 5 samples, seed 0. Copy = word F1 ≥ 0.8 with the previous user message.
Differences are 8B minus 1B (or 8B minus B4) on the same examples, with paired bootstrap 95% CIs.

## Results

**Baselines (no training), 1B → 8B:**

| | B0 P(open) after answer | B1 prompted: empty / closed | B2 user header: reply NLL, F1 | B3 untrained tags: reply NLL, closed |
|---|---|---|---|---|
| 1B | 8.0e-9 | 99% / 26% | 4.20, 0.106 | 4.63, 0% |
| 8B | 3.0e-8 | 0% / 92% | 3.28, 0.162 | 7.61, 0% |

The untrained 8B still never starts a guess on its own. Unlike the 1B it follows the prompt (B1 writes a
guess and closes it 92% of the time), but those guesses are far from the real message (F1 0.078). The
hand-inserted user header (B2) is the strongest baseline again. The mean-initialized tags (B3) hurt the 8B
more than the 1B (reply NLL 7.61).

**Trained tags (E1) and copy baseline (B4):**

| | 1B E1 | 8B E1 | B4 copy |
|---|---|---|---|
| Opens the tag after the answer (P, mean) | 0.991 | 1.000 | – |
| Reply NLL (826) | 2.686 | **2.321** | – |
| Greedy: opened / closed and stopped | 99% / 84% | 100% / 81% | – |
| Greedy: copies previous user message | 51% (72/140) | 45% (63/140) | 100% |
| Greedy: word F1 | 0.269 | **0.323** | **0.363** |
| Greedy, guesses that do not copy: word F1 | 0.129 (n=68) | **0.235** (n=77) | – |
| Sampled: copies / word F1 | 13% / 0.187 | 14% / 0.201 | – |
| Sampled: best of 5 word F1 (oracle) | 0.336 | 0.372 | – |
| Sampled: stopped / distinct guesses of 5 | 86% / 4.8 | 85% / 4.8 | – |

**Paired differences:**

| | Difference | 95% CI |
|---|---|---|
| Reply NLL, 8B − 1B (826) | −0.364 | −0.397 to −0.333 |
| Greedy F1, 8B − 1B (140) | +0.054 | +0.006 to +0.104 |
| Greedy F1, 8B − B4 (140) | −0.040 | −0.088 to +0.007 |
| Sampled F1, 8B − 1B (140) | +0.014 | −0.008 to +0.036 |
| Best of 5 F1, 8B − B4 (140) | +0.009 | −0.040 to +0.060 |

**Per category** (20 generated guesses each; greedy word F1, and % that copy):

| Category | 1B F1 | 8B F1 | B4 F1 | 1B copies | 8B copies | 8B best of 5 |
|---|---|---|---|---|---|---|
| follow_up | 0.147 | 0.164 | 0.167 | 55% | 45% | 0.202 |
| rephrase | 0.566 | 0.522 | 0.882 | 55% | 45% | 0.568 |
| exact_repeat | 0.711 | 0.832 | 1.000 | 65% | 75% | 0.841 |
| correction | 0.171 | **0.198** | 0.187 | 40% | 30% | 0.256 |
| code | 0.144 | 0.187 | 0.225 | 45% | 30% | 0.239 |
| new_topic | 0.030 | **0.070** | 0.023 | 60% | 55% | 0.107 |
| short_reply | 0.111 | **0.286** | 0.054 | 40% | 35% | 0.388 |

Copying wins only where the real message repeats or rephrases the previous one. In corrections, new topics
and short replies the 8B's greedy guess beats copying; in follow-ups it ties. Example (correction): the real
reply was "No, I think it has a male singer."; the 8B guessed "No, it was not Evanescence."; the 1B guessed
"Okay.". Example (short_reply): real "No.", 8B "No.", 1B "No, it is not.".

**Kept vs dropped guesses** (same 50 conversations as [kept_guesses.md](kept_guesses.md), positions 2–4,
B minus A = keep minus drop):

| | 1B | 8B |
|---|---|---|
| Word F1 | −0.042 (−0.071 to −0.016) | −0.067 (−0.106 to −0.031) |
| Reply NLL | +0.112 (+0.072 to +0.156) | +0.112 (+0.084 to +0.145) |
| Repeats its own earlier guess | 29% → 83% | 23% → 66% |
| Stops after closing the tag | 84% → 79% | **90% → 34%** |
| Answer NLL (real assistant answer) | −0.14 (−0.17 to −0.11) | −0.64 (−0.78 to −0.52) |

Keeping old guesses hurts the 8B too, and more: guesses get worse and the model mostly stops ending its
turn after the guess. Dropping old guesses stays the design. The lower answer NLL when guesses are kept is
larger on the 8B; it is recorded here, not explained.

## Conclusions

1. **The method transfers.** Training only 16,384 numbers makes Llama 3 8B open the tag after every answer, write a guess and stop 81% of the time, as on the 1B.
2. **The 8B anticipates better, modestly.** Reply NLL −0.36 and greedy F1 +0.054 over the 1B, both with CIs that exclude zero. The gain comes mostly from the guesses that do not copy (F1 0.235 vs 0.129).
3. **Copying is reduced, not solved.** 45% of greedy guesses still copy the previous user message (1B 51%). Overall, copying is still not beaten (−0.040, CI includes 0), but the 8B beats it on corrections, new topics and short replies, which are the categories where a guess could signal a misunderstanding.
4. **Sampling gives the same picture as on the 1B:** copying drops to 14% and each sample is further from the real message (F1 0.20).
5. **Old guesses stay out of the context.** Keeping them hurts more on the 8B and breaks stopping (34%).
6. **Is the larger model's anticipation "more meaningful"?** Somewhat: it is closer to the real message and copies less, and in the categories that matter for misunderstanding it beats copying. Whether the gap between its guess and the real message carries information about the conversation is the next experiment (step 4 of the plan); these results do not answer it.

## Limits

- One training run, one seed; 140 generated guesses per condition (20 per category).
- Word F1 measures word overlap only, not meaning.
- Dev data: 1 of 14 WildChat files.
- 8B evaluations ran on the GPU, the 1B's on the Mac (except the original 1B E1 run); the 1B reproduced across the two within small differences ([trained_tags.md](trained_tags.md)).
- Categories are rule-based and not yet hand-checked ([data.md](data.md)).

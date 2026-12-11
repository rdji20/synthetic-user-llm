# Meaning evaluation: do the predicted user messages anticipate the real one in meaning?

Final evaluation of the project's first experiment. Until now predictions were judged by word overlap
(word F1), which counts shared words, not shared meaning. This evaluation judges the **predictions we already
have** in three further ways, with no new generation and no training:

| Method | What it judges | Status |
|---|---|---|
| BERTScore | similarity of meaning between prediction and real message, from a separate language model's word representations | **done** |
| Language-model judge | whether the prediction anticipates the user's intention (0–3 scale below) | **done** (Claude Opus 5.5, blind, 2026-12-10) |
| Human ratings | the same 0–3 scale, on 50 examples, with the methods hidden; also checks the language-model judge | **done** (one rater, 2026-12-10) |

This follows the evaluation types used in Minnow (Wang, Jiang, Linzen & Lake, 2025): BERTScore, a language
model as judge, and a smaller human evaluation. The sample sizes and the 0–3 scale are our own design.

**Rating scale (judge and humans):** 0 = different intention; 1 = related topic but different intention;
2 = partially anticipates the intention; 3 = correctly anticipates the intention.

## Data and methods compared

The 140 test examples that already have generated predictions (20 per category, from
`test_balanced.jsonl`). All five methods have predictions for exactly the same 140 examples.

| Name | Prediction |
|---|---|
| E1_1b | trained tags, Llama 3.2 1B, greedy guess ([trained_tags.md](trained_tags.md)) |
| E1_8b | trained tags, Llama 3 8B, greedy guess ([trained_tags_8b.md](trained_tags_8b.md)) |
| B2_8b | original 8B, no training, continuing after its own user header ([baselines.md](baselines.md)) |
| B2_1b | original 1B, same |
| B4 | no model: the user's previous message (copy baseline) |

B2 is the comparison that tells whether our two tokens add anything over the untrained model; B4 tells whether
the predictions beat simply repeating the user.

```bash
.venv/bin/python evaluation/meaning_eval.py collect bertscore sheet
```

Outputs in `results/meaning_eval/`: `predictions.jsonl` (every example with all predictions and scores),
`bertscore_summary.json`, `rating_sheet.html`, `rating_key.json`.

## BERTScore

**Setup:** `bert-score` 0.3.13, its English default (`roberta-large`, layer 17), F1, rescaled with its
published baseline, so that unrelated sentences score near 0 and identical ones 1 (scores can be negative).
One prediction is empty (E1_1b); BERTScore cannot score empty text here, and its own rule would give −4.9, far
below the worst real prediction (−0.76), so the empty prediction gets the worst real score instead.

**First check, on the example that motivated this evaluation.** Real message: "How does LoRA work
internally?" Prediction A: "Can you explain the mechanics behind LoRA?" (same intention, different words).
Prediction B: "What is LoRA?" (shares more words, different intention). BERTScore: **A 0.49, B 0.59.** It
prefers B, so on this example it does not fix the problem of word overlap: it also leans on shared wording.

**Results (mean over 140 examples):**

| Method | BERTScore | Word overlap |
|---|---|---|
| E1_1b | 0.191 | 0.269 |
| E1_8b | **0.242** | 0.323 |
| B2_8b | 0.012 | 0.162 |
| B2_1b | −0.070 | 0.106 |
| B4 (copy) | **0.288** | 0.363 |

**Paired differences** (same examples, bootstrap 95% intervals):

| Comparison | BERTScore | Word overlap |
|---|---|---|
| E1_8b − B2_8b (trained vs original 8B) | **+0.230 (+0.169 to +0.293)** | +0.160 (+0.108 to +0.216) |
| E1_1b − B2_1b (trained vs original 1B) | **+0.261 (+0.197 to +0.324)** | +0.162 (+0.109 to +0.218) |
| E1_8b − E1_1b | +0.051 (−0.002 to +0.106) | +0.054 (+0.006 to +0.104) |
| E1_8b − B4 | −0.046 (−0.097 to +0.003) | −0.040 (−0.088 to +0.007) |
| E1_1b − B4 | −0.097 (−0.153 to −0.046) | −0.094 (−0.141 to −0.052) |

**Per category (BERTScore):**

| Category | E1_1b | E1_8b | B2_8b | B2_1b | B4 |
|---|---|---|---|---|---|
| exact_repeat | 0.684 | 0.819 | 0.299 | −0.064 | 1.000 |
| rephrase | 0.445 | 0.444 | −0.015 | 0.002 | 0.765 |
| correction | 0.251 | **0.258** | 0.117 | 0.062 | 0.219 |
| follow_up | 0.108 | **0.139** | −0.009 | −0.071 | 0.118 |
| short_reply | 0.125 | **0.237** | −0.016 | −0.065 | 0.052 |
| new_topic | −0.100 | **−0.061** | −0.124 | −0.185 | −0.133 |
| code | −0.176 | −0.145 | −0.169 | −0.167 | **−0.005** |

**Reading (BERTScore):**
1. **The trained tokens clearly beat the untrained model** on both sizes (+0.23 and +0.26), with intervals far from zero. Training the two tokens adds real anticipation ability over the original model writing as the user.
2. **The 8B is better than the 1B**, by about as much as with word overlap; this time the interval just touches zero.
3. **Copying the previous message still scores highest on average.** The 8B beats it in corrections, follow-ups, short replies and new topics; copying wins where users repeat or rephrase themselves, and in code.
4. **BERTScore tells the same story as word overlap** and, on the LoRA example, shares its bias toward shared wording. Whether the predictions anticipate *intention* needs the judge and the human ratings.

## Language-model judge

**Judge:** Claude Opus 5.5, run as four Claude Code agents (35 examples each) rather than through the API, on
2026-12-10. Each agent saw only the rating instructions and its batch file: per example the user's previous
message, the assistant's answer, the real next message, and the predictions of E1_1b, E1_8b, B2_8b and B4,
prepared exactly as on the human sheet (identical texts merged, chat-format markers hidden, order shuffled,
labelled A, B, C, ...). Method names, the human ratings and the rest of the project were not given, and the
agents were told to open nothing else and to judge each prediction by reading, not by automatic scoring. The
labels were mapped back to methods afterwards with `judge_key.json`. The same prompt can be sent through the API
(`llm_judge.py run`) for a fully scripted rerun.

```bash
.venv/bin/python evaluation/llm_judge.py export --dir <folder>     # blinded batches + instructions
# (judges rate each batch, writing ratings_N.json = {example id: {label: rating}})
.venv/bin/python evaluation/llm_judge.py import --dir results/meaning_eval/judge_ratings
.venv/bin/python evaluation/llm_judge.py summary
```

Outputs: `judge_ratings/` (the judges' raw answers), `judge_examples.jsonl`, `judge_summary.json`.

**Results (140 examples, 452 ratings):**

| Method | Mean rating (0–3) | Rated 2 or 3 |
|---|---|---|
| E1_1b (trained tags, 1B) | 1.40 | 37% |
| E1_8b (trained tags, 8B) | **1.64** | **53%** |
| B2_8b (original 8B) | 0.98 | 22% |
| B4 (copy previous message) | 1.53 | 43% |

| Comparison | Difference (bootstrap 95% interval) |
|---|---|
| E1_8b − B2_8b (trained vs original 8B) | **+0.66 (+0.49 to +0.83)** |
| E1_8b − E1_1b | **+0.24 (+0.11 to +0.37)** |
| E1_8b − B4 | +0.11 (−0.03 to +0.24) |
| E1_1b − B4 | −0.13 (−0.26 to 0.00) |

Per category (mean rating, 20 examples each): the trained 8B is rated above copying in follow_up (1.10 vs 1.00),
new_topic (0.85 vs 0.60), short_reply (2.05 vs 1.25) and code (1.40 vs 1.30), equal in correction (1.55), below
in exact_repeat (2.75 vs 3.00) and rephrase (1.75 vs 2.00).

**Agreement with the human ratings** (the 50 examples both rated, 200 method ratings): same score 50% of the
time, within one point 88%, rank agreement 0.60; the judge's average is the same as the human's (−0.02). Every
prediction identical to the real message (26) was rated 3. The one systematic difference is the 8B against
copying: on these 50 examples the human preferred the copy in 16 and the 8B in 6; the judge agreed in 5 and 5
of those, and called most of the rest (10 of the 16) a tie. On the same 50 examples the judge's means are
E1_8b 1.72, B4 1.62 (human: 1.52, 1.76).

**Reading (judge):**
1. **Training the two tokens clearly helps** (8B: +0.66 over the original model), as with every other measure.
2. **The 8B anticipates intention better than the 1B** (+0.24, clearly above zero), which the human ratings did not show.
3. **The trained 8B and copying the previous message are about equal**; the judge puts the 8B slightly ahead, the human puts copying ahead, and neither difference is clearly different from zero. The 8B is ahead where users move on (short replies, follow-ups, new topics) and behind where they repeat or rephrase themselves.

## Human ratings

`results/meaning_eval/rating_sheet.html`: 50 examples drawn at random from the 140 (seed 0). For each example
it shows the user's previous message, the assistant's answer, what the user actually wrote next, and the
predictions of E1_1b, E1_8b, B2_8b and B4 in random order with their sources hidden. Identical predictions
(often a trained model's copy and B4) are shown once and the rating counts for each method that produced it:
171 texts to rate. Ratings save in the browser as you go; "Export ratings" downloads `ratings.json`, scored with:

```bash
.venv/bin/python evaluation/meaning_eval.py ratings --ratings ~/Downloads/ratings.json
```

**Rated by one person (the author), 2026-12-10, all 171 texts.** Ratings: `results/meaning_eval/ratings_roberto.json`;
summary: `human_summary.json`. The rating key was checked to be identical before and after the chat-format markers
were hidden, so every score is attached to the right prediction.

| Method | Mean rating (0–3) | Rated 2 or 3 | 0 / 1 / 2 / 3 |
|---|---|---|---|
| E1_1b (trained tags, 1B) | 1.58 | 48% | 9 / 17 / 10 / 14 |
| E1_8b (trained tags, 8B) | 1.52 | 42% | 10 / 19 / 6 / 15 |
| B2_8b (original 8B) | 1.04 | 26% | 17 / 20 / 7 / 6 |
| B4 (copy previous message) | **1.76** | **58%** | 9 / 12 / 11 / 18 |

**Paired differences** (same 50 examples, bootstrap 95% intervals; examples better / worse / equal):

| Comparison | Difference | Better / worse / equal |
|---|---|---|
| E1_8b − B2_8b (trained vs original 8B) | **+0.48 (+0.16 to +0.80)** | 18 / 9 / 23 |
| E1_8b − E1_1b | −0.06 (−0.30 to +0.16) | 9 / 9 / 32 |
| E1_8b − B4 | −0.24 (−0.56 to +0.10) | 6 / 16 / 28 |
| E1_1b − B4 | −0.18 (−0.42 to +0.08) | 5 / 13 / 32 |

On the 39 examples where the 8B's guess is not a copy of the previous message: 8B 1.21, copy 1.51.

**Per category** (mean rating; few examples each, 4–11): the trained 8B rates above copying in follow_up (1.75 vs
1.25), new_topic (1.00 vs 0.80) and short_reply (1.29 vs 0.57); copying rates higher in code, correction,
exact_repeat and rephrase.

**Rater consistency:** all 11 predictions identical to the real message were rated 3. Ratings agree moderately
with the automatic scores (rank agreement 0.60 with BERTScore, 0.67 with word overlap). The largest
disagreements are code examples where the prediction and the real message both submit code for checking: rated
3 for the same intention although the words differ.

**Reading (human ratings):**
1. **Training the two tokens clearly helps:** the trained 8B anticipates the user's intention better than the original 8B (+0.48; better in 18 examples, worse in 9).
2. **Copying the previous message is still rated highest**; neither trained model beats it, though the differences are not clearly different from zero on 50 examples.
3. **The 8B is not rated better than the 1B** on intention, although its word overlap and meaning score are slightly higher.
4. The ranking matches BERTScore and word overlap: copy > trained tags > original model.

Limits of the human ratings: one rater, who knows the project; 50 examples; blinding imperfect (see Limits).

## Conclusions

All four measures (word overlap, BERTScore, the judge and the human ratings) agree on two points and differ on one:

1. **The two trained tokens give the model a real ability to anticipate the next user message.** Compared with the same model writing as the user without training, the guesses are better on every measure, clearly (8B: +0.23 BERTScore, +0.66 judge, +0.48 human).
2. **The anticipation is modest.** About half of the trained 8B's guesses are rated as at least partly anticipating the user's intention (judge 53%, human 42%).
3. **Against simply repeating the user's previous message, the result is a draw.** Word overlap, BERTScore and the human rater put copying slightly ahead; the judge puts the 8B slightly ahead; no difference is clearly different from zero. The trained models are better where the user moves on (short replies, follow-ups, new topics) and worse where the user repeats or rephrases.
4. Whether the 8B anticipates intention better than the 1B is unclear: the judge says yes, the human ratings say no.

## Limits

- 140 examples, 20 per category; human ratings on 50 only.
- Blinding is imperfect: the copy baseline is recognizable (it repeats the previous message, which the sheet shows), and the original model often writes an assistant-style answer instead of a user message. Its chat-format markers (e.g. "assistant<|end_header_id|>", in 28 of its predictions) are removed from the sheet so they do not give it away; the words are shown unchanged.
- BERTScore's rescaling baseline and model are the library defaults; other choices could shift the numbers, not obviously the ranking.
- Greedy predictions only (no sampled ones).
- The judge is one model (Claude Opus 5.5) run as Claude Code agents; it was told not to look beyond its batch
  file, which cannot be strictly enforced. A rerun through the API (`llm_judge.py run`) would make it fully scripted.
- The human ratings come from one rater who designed the project.

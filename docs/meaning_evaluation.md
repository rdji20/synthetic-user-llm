# Meaning evaluation: do the predicted user messages anticipate the real one in meaning?

Final evaluation of the project's first experiment. Until now predictions were judged by word overlap
(word F1), which counts shared words, not shared meaning. This evaluation judges the **predictions we already
have** in three further ways, with no new generation and no training:

| Method | What it judges | Status |
|---|---|---|
| BERTScore | similarity of meaning between prediction and real message, from a separate language model's word representations | **done** |
| Language-model judge | whether the prediction anticipates the user's intention (0–3 scale below) | not run yet |
| Human ratings | the same 0–3 scale, on 50 examples, with the methods hidden; also checks the language-model judge | sheet ready, not rated yet |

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

Not run yet.

## Human ratings

`results/meaning_eval/rating_sheet.html`: 50 examples drawn at random from the 140 (seed 0). For each example
it shows the user's previous message, the assistant's answer, what the user actually wrote next, and the
predictions of E1_1b, E1_8b, B2_8b and B4 in random order with their sources hidden. Identical predictions
(often a trained model's copy and B4) are shown once and the rating counts for each method that produced it:
171 texts to rate. Ratings save in the browser as you go; "Export ratings" downloads `ratings.json`, scored with:

```bash
.venv/bin/python evaluation/meaning_eval.py ratings --ratings ~/Downloads/ratings.json
```

Not rated yet.

## Limits

- 140 examples, 20 per category; human ratings on 50 only.
- Blinding is imperfect: the copy baseline is recognizable (it repeats the previous message, which the sheet shows), and the original model often writes an assistant-style answer instead of a user message. Its chat-format markers (e.g. "assistant<|end_header_id|>", in 28 of its predictions) are removed from the sheet so they do not give it away; the words are shown unchanged.
- BERTScore's rescaling baseline and model are the library defaults; other choices could shift the numbers, not obviously the ranking.
- Greedy predictions only (no sampled ones).

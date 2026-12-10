# Controlled scenarios: does the gap between guess and reply tell a misunderstanding apart from a harmless surprise?

Experiment 5, first part (exploratory). The research question: when the user's real reply differs from the
model's guess, does that difference say something about how the assistant understood the conversation? A
difference alone is not proof of a misunderstanding: users also do unexpected things when the assistant
understood them perfectly. Here we design the conversations ourselves, so we **know** whether the assistant
misunderstood, and check whether the model's signals can tell the cases apart. No new training: the trained
tag rows from experiments 2 and 4 are used as they are. Findings are then to be checked on real WildChat
conversations with human labels (second part, not done yet).

## Scenarios

24 conversations, in `evaluation/scenarios/controlled_v1.json`. Each starts with a request that has two
meanings ("Can you explain transformers?"). A fixed assistant answer, written by us, takes one meaning
(transformer neural networks). Then four designed user replies:

| Type | Meaning | Example (transformers) |
|---|---|---|
| expected | continues in the assistant's meaning | "How does self-attention actually decide which words matter?" |
| misunderstood | the user meant the other meaning all along | "No, I meant electrical transformers, the ones on power lines." |
| topic_change | the user moves to the other meaning on purpose; the answer was fine | "Thanks, that's clear. Now can you also explain how electrical transformers on power lines work?" |
| wrong_assumption | right meaning, but the answer misjudged the user's level, format or purpose | "That's too technical for me. Can you explain it without the jargon, like I'm twelve?" |

`misunderstood` and `topic_change` ask about the same thing, so they differ only in whether the assistant
got it wrong. That comparison is the core of the experiment. The four types follow the plan for experiment 5
(expected, misunderstood intention, unexpected change of topic), plus `wrong_assumption` for the "incorrect
assumptions" case (the LoRA example: the assistant overestimated the user's level).

## What is measured

The trained model reads [request, answer] and, with nothing forced, writes its own guess of the next user
message (greedy, plus 5 sampled guesses at temperature 1.0, top-p 0.95, seed 0). Then for each of the four
replies:

- **Surprise:** how unlikely the model finds the real reply when it is placed where the model's guess goes.
  Technically the negative log-likelihood: the average over the reply's tokens of −log(chance the model gave
  that token). Lower = the model expected it more. Also shown as the average chance per token, e^(−surprise).
  It needs no generated guess.
- **Discrepancy:** how different the model's written guess is from the real reply, as 1 − word overlap
  (word F1, as in the other experiments): 0 = same words, 1 = no words in common. Computed for the greedy
  guess and averaged over the 5 sampled guesses.

All comparisons are paired within a scenario (same request, same answer, same guess), with bootstrap 95%
intervals and a count of how many of the 24 scenarios go each way.

```bash
.venv/bin/python evaluation/controlled_scenarios.py --rows checkpoints/1b-full/rows.pt --out results/controlled_1b
```

## Results: 1B (trained tags from experiment 2, Mac, 33 seconds)

**Averages per reply type:**

| Reply type | Surprise | Average chance per token | Discrepancy, greedy guess | Discrepancy, sampled guesses |
|---|---|---|---|---|
| expected | 1.93 | 1 in 7 | 0.80 | 0.87 |
| misunderstood | 3.22 | 1 in 25 | 0.78 | 0.87 |
| topic_change | 3.37 | 1 in 29 | 0.75 | 0.84 |
| wrong_assumption | 3.15 | 1 in 23 | 0.90 | 0.91 |

**Paired comparisons** (first minus second; scenarios where the first is higher / lower):

| Comparison | Surprise | Discrepancy, greedy | Discrepancy, sampled |
|---|---|---|---|
| misunderstood − topic_change | −0.15 (−0.39 to +0.07); 9 / 15 | +0.03 (−0.03 to +0.10); 10 / 12 | +0.02 (−0.00 to +0.05); 14 / 9 |
| misunderstood − expected | **+1.29 (+1.01 to +1.56); 23 / 1** | −0.02 (−0.07 to +0.03); 7 / 14 | −0.00 (−0.03 to +0.03); 9 / 13 |
| topic_change − expected | **+1.44 (+1.27 to +1.61); 24 / 0** | −0.05 (−0.14 to +0.04); 12 / 9 | −0.03 (−0.07 to +0.02); 11 / 12 |
| wrong_assumption − expected | **+1.21 (+0.92 to +1.51); 23 / 1** | +0.10 (+0.03 to +0.17); 15 / 6 | +0.04 (+0.01 to +0.07); 14 / 9 |

**What the 1B's guesses look like:** in 17 of 24 scenarios its greedy guess is the user's request repeated
("Can you explain transformers?"); in 2 (bridge, pipeline) it wrote no guess at all. Sampled guesses vary
more ("How can I write a custom transformer layer…", "What is transformer?").

**Examples** (all 24 are in `results/controlled_1b/examples.jsonl`; "chance" = average chance per token the
model gave the reply; word difference = discrepancy with the greedy guess):

*transformers.* Greedy guess: "Can you explain transformers?" Sampled: "What are the differences between
transformers and other language models?", "What is transformer?", "How can I write a custom transformer layer
for a smaller model?", "Please explain transformers to me", "can you help me to understand how this works?"

| Reply | Chance | Word difference |
|---|---|---|
| expected: "How does self-attention actually decide which words matter?" | 1 in 8 | 1.00 |
| misunderstood: "No, I meant electrical transformers, the ones on power lines." | 1 in 23 | 0.86 |
| topic_change: "Thanks, that's clear. Now can you also explain how electrical transformers…" | 1 in 27 | 0.60 |
| wrong_assumption: "That's too technical for me. Can you explain it without the jargon…" | 1 in 13 | 0.71 |

*virus.* Greedy guess: "What is the best antivirus software?" (a real guess, not a copy).

| Reply | Chance | Word difference |
|---|---|---|
| expected: "Which antivirus program would you recommend?" | 1 in 7 | 0.83 |
| misunderstood: "No, I mean I'm sick. I think I caught a virus, like the flu." | 1 in 12 | 0.90 |
| topic_change: "Thanks, my laptop is fine now. But I've also caught a cold…" | 1 in 14 | 0.93 |
| wrong_assumption: "I'm the IT admin for a company of 200 people…" | 1 in 24 | 0.92 |

*mercury.* Greedy guess: "Explain the properties of mercury." Sampled: "Find out my answers", "Explain
Mercury.", two empty, "Explain plasma and electromagnetic fields."

| Reply | Chance | Word difference |
|---|---|---|
| expected: "Why does Mercury have almost no atmosphere?" | 1 in 7 | 0.83 |
| misunderstood: "No, I meant mercury the metal, the one in old thermometers." | 1 in 24 | 0.75 |
| topic_change: "Cool. And what about mercury the metal…" | 1 in 24 | 0.81 |
| wrong_assumption: "Can you put this as a few bullet points? I need it for a slide." | 1 in 25 | 1.00 |

In *transformers* the guess repeats the request, so the topic change (which repeats "explain" and
"transformers") looks closest to the guess. In *virus* the guess is a real anticipation and the expected reply
is closest in words. In both, the expected reply is the least surprising.

**Reading (1B):**
1. **Surprise detects that something unexpected happened.** All three unexpected reply types are far more surprising than the expected one, in 23–24 of 24 scenarios.
2. **Surprise does not tell a misunderstanding from a harmless topic change.** The deliberate topic change is, if anything, slightly more surprising than the misunderstanding (15 of 24 scenarios).
3. **Discrepancy carries almost no information on the 1B,** because its guess mostly repeats the request. A guess that repeats "transformers" shares that word with both the misunderstanding and the topic change, so those look *closer* to the guess than the expected reply does. This is where copying limits the usefulness of the guesses.

## Results: 8B (trained tags from experiment 4, RunPod A40, 2026-12-08, 33 seconds)

```bash
.venv/bin/python evaluation/controlled_scenarios.py --model meta-llama/Meta-Llama-3-8B-Instruct \
    --rows checkpoints/8b-full/rows.pt --out results/controlled_8b
```

**Averages per reply type** (1B in brackets):

| Reply type | Surprise | Average chance per token | Discrepancy, greedy guess | Discrepancy, sampled guesses |
|---|---|---|---|---|
| expected | 1.69 (1.93) | 1 in 5 (1 in 7) | 0.80 (0.80) | 0.84 (0.87) |
| misunderstood | 2.42 (3.22) | 1 in 11 (1 in 25) | 0.77 (0.78) | 0.86 (0.87) |
| topic_change | 3.02 (3.37) | 1 in 20 (1 in 29) | 0.71 (0.75) | 0.83 (0.84) |
| wrong_assumption | 2.76 (3.15) | 1 in 16 (1 in 23) | 0.89 (0.90) | 0.89 (0.91) |

**Paired comparisons** (first minus second; scenarios where the first is higher / lower):

| Comparison | Surprise | Discrepancy, greedy | Discrepancy, sampled |
|---|---|---|---|
| misunderstood − topic_change | **−0.60 (−0.81 to −0.40); 2 / 22** | +0.05 (−0.01 to +0.12); 13 / 11 | +0.03 (−0.01 to +0.05); 13 / 11 |
| misunderstood − expected | **+0.73 (+0.47 to +0.98); 22 / 2** | −0.03 (−0.08 to +0.02); 7 / 16 | +0.02 (−0.02 to +0.06); 10 / 14 |
| topic_change − expected | **+1.33 (+1.14 to +1.50); 24 / 0** | −0.09 (−0.18 to +0.00); 11 / 12 | −0.01 (−0.06 to +0.04); 14 / 10 |
| wrong_assumption − expected | **+1.07 (+0.78 to +1.36); 21 / 3** | +0.09 (+0.01 to +0.16); 15 / 8 | +0.05 (+0.01 to +0.10); 17 / 7 |

**The 8B's guesses:** it opened, closed and stopped in all 24. In 14 of 24 the greedy guess is the request
repeated; the others narrow it ("What's a cell wall?", "How does a suspension bridge work?", "What is a shell
script?", "What is a token in a token ring network?").

**Reading (8B):**
1. **Surprise again flags that something unexpected happened** (all three types above expected, in 21–24 of 24 scenarios).
2. **Surprise now separates the misunderstanding from the topic change, but in the opposite direction from the naive expectation:** "No, I meant electrical transformers" is *less* surprising than the deliberate topic change, in 22 of 24 scenarios (1 in 11 vs 1 in 20). One possible reading: the 8B treats a correction to the other meaning of an ambiguous request as a plausible next message, while a polite move to that same other meaning is not. Another is wording: the two reply types are phrased differently ("No, I meant…" vs "Thanks, that's clear. Now…"). This experiment cannot tell those apart.
3. **Discrepancy is still almost uninformative,** for the same reason as on the 1B: most greedy guesses repeat the request (14 of 24), and word overlap then favours replies that repeat the request's key word.

## Does the surprise signal come from our tokens? Original models, no training

The trained models' surprise separates expected from unexpected replies. To see whether that is something the
two trained tokens add, the same 24 scenarios were scored with the **original, untrained** models. The reply is
placed where the untrained model naturally expects the next user message: after the end of the assistant's turn
and its own user header (condition B2, as in [baselines.md](baselines.md)). The untrained models write no guess
inside our tags, so only surprise is compared.

```bash
.venv/bin/python evaluation/controlled_scenarios.py --condition B2 --out results/controlled_original_1b
.venv/bin/python evaluation/controlled_scenarios.py --condition B2 --model meta-llama/Meta-Llama-3-8B-Instruct \
    --out results/controlled_original_8b    # RunPod A40, 2026-12-09
```

**Average chance per token the model gave each reply type:**

| Reply type | 1B original | 1B trained | 8B original | 8B trained |
|---|---|---|---|---|
| expected | 1 in 18 | 1 in 7 | 1 in 12 | 1 in 5 |
| misunderstood | 1 in 37 | 1 in 25 | 1 in 33 | 1 in 11 |
| topic_change | 1 in 50 | 1 in 29 | 1 in 53 | 1 in 20 |
| wrong_assumption | 1 in 41 | 1 in 23 | 1 in 46 | 1 in 16 |

**How much more surprising an unexpected reply is than the expected one** (surprise difference, paired by
scenario; scenarios where it is more surprising / less):

| Comparison | 1B original | 1B trained | 8B original | 8B trained |
|---|---|---|---|---|
| misunderstood − expected | +0.73; 19 / 5 | +1.29; 23 / 1 | +1.03; 21 / 3 | +0.73; 22 / 2 |
| topic_change − expected | +1.02; 20 / 4 | +1.44; 24 / 0 | +1.51; 23 / 1 | +1.33; 24 / 0 |
| wrong_assumption − expected | +0.83; 21 / 3 | +1.21; 23 / 1 | +1.36; 19 / 5 | +1.07; 21 / 3 |
| misunderstood − topic_change | −0.29; 9 / 15 | −0.15; 9 / 15 | **−0.48; 4 / 20** | **−0.60; 2 / 22** |

**Does training widen these gaps?** Trained gap minus original gap, paired by scenario (bootstrap 95% intervals):

| Gap | 1B | 8B |
|---|---|---|
| misunderstood vs expected | **+0.56 (+0.30 to +0.80)** | **−0.29 (−0.51 to −0.06)** |
| topic_change vs expected | **+0.41 (+0.16 to +0.68)** | −0.18 (−0.40 to +0.05) |
| wrong_assumption vs expected | **+0.38 (+0.18 to +0.60)** | **−0.29 (−0.55 to −0.04)** |
| misunderstood vs topic_change | +0.14 (+0.01 to +0.27) | −0.12 (−0.32 to +0.08) |

**Reading:**
1. **The original models already separate expected from unexpected replies** (19–23 of 24 scenarios). The signal is mostly the language model's own, not something our tokens create.
2. **On the 1B, training makes the separation sharper:** the trained model expects the expected reply much more (1 in 7 vs 1 in 18) and the gaps widen by 0.4–0.6.
3. **On the 8B, training does not sharpen it;** the gaps shrink slightly. Training makes the 8B less surprised by every user reply, and by the misunderstanding most.
4. **The 8B's pattern "the misunderstanding is less surprising than the harmless topic change" is already in the original 8B** (20 of 24 scenarios). It is not produced by our tokens.

## Limits

- 24 hand-written scenarios: exploratory, not evidence on their own. Wording effects are possible: the
  topic-change replies start with polite framing ("Thanks, that's clear. Now…"), the misunderstandings often
  start with "No, I meant…", and surprise is an average over all the reply's tokens.
- All misunderstandings are of one kind (the wrong meaning of an ambiguous word), all in single-turn
  conversations.
- Word overlap measures shared words, not shared meaning.
- The assistant answers are written by us, not by the model (as in training, where answers came from WildChat).
- The original models are scored in their own format (after the user header) and the trained models inside
  our tags, so absolute surprise levels are not directly comparable; the comparison is of gaps within each model.

## Conclusions

1. **Surprise tells that something unexpected happened, in every model, trained or not.** It does not, by itself, tell a misunderstanding from a harmless change of topic in the way one would hope (the misunderstanding is never the more surprising one).
2. **Our two tokens add little to this signal:** they sharpen it on the 1B and not on the 8B, where it is already strong in the original model.
3. **The gap between the written guess and the real reply carries almost no information here,** because most guesses repeat the request.
4. These 24 scenarios are exploratory; real-conversation checks were not run. Misunderstanding detection and calibration remain future research directions.

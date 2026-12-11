# synthetic-user-llm

Teaching a conversational LLM to anticipate the user's next message with two learned tokens.

**Released models** (only the two trained token rows plus a loader; the base model comes from Meta):
[rdji20/Llama-3.2-1B-Expectation](https://huggingface.co/rdji20/Llama-3.2-1B-Expectation) and
[rdji20/Llama-3-8B-Expectation](https://huggingface.co/rdji20/Llama-3-8B-Expectation). They are built by
`release/build.py`; results and limits are in `docs/meaning_evaluation.md`.

After every answer, the assistant also writes its prediction of what the user will say next,
wrapped in two new tokens that are hidden from the user:

```
<|start_header_id|>assistant<|end_header_id|>

LoRA is a parameter-efficient fine-tuning method...<user_synthetic>How is it different from full fine-tuning?</user_synthetic><|eot_id|>
```

The prediction is not the goal in itself. Once the real user replies, the model has both its
expectation and the observation in context. The research question is whether the gap between them
carries information about how the model interpreted the conversation, and later whether the model
can use it (adaptation, calibration).

## Research stages

| Stage | Question |
|---|---|
| MVP: anticipation | Can training only the two token embeddings make the model emit `<user_synthetic>…</user_synthetic>` on its own, and how close are its predictions to real users? |
| V2: adaptation | Does keeping its own prediction in context improve the next answer? |
| V3: calibration | Can prediction errors make later predictions and decisions more reliable? |

## Settled decisions

| Component | Decision |
|---|---|
| Main model | `meta-llama/Meta-Llama-3-8B-Instruct` (same model family as Minnow) |
| Local development model | `meta-llama/Llama-3.2-1B-Instruct` (same tokenizer; tied embeddings) |
| Fallback / second model | `meta-llama/Llama-3.1-8B-Instruct` |
| Training method | Minnow-style selective token training (Wang, Jiang, Linzen & Lake, EMNLP 2025): freeze everything, train only the input + output embeddings of the two tokens, initialized to the mean embedding |
| Trainable parameters | 16,384 on 8B (2 × 4096 × 2, untied); 4,096 on 1B (2 × 2048, tied) |
| Not used | LoRA, quantization, RL, extra tokens |
| Tokens | `<user_synthetic>` and `</user_synthetic>`, implemented by renaming two unused Llama 3 reserved special-token slots (no embedding resize) |
| Data | WildChat-1M (filtered, ODC-BY). Target = the real next user message, verbatim ("Method 1") |
| Hardware | MacBook M3 Pro 18 GB for development and evaluation; rented RunPod GPU for training (1B run: 1× NVIDIA A40 48 GB) |
| Publication | Code on GitHub, weights on Hugging Face |

## Design defaults (to confirm as we build)

- **Chat format:** we render the Llama 3 format ourselves (`src/chat_format.py`) with no system header, for every model. Llama 3.1/3.2 templates inject "Cutting Knowledge Date / Today Date: <today>", which would make data depend on the build date and differ between the 1B and 8B.
- **Token placement:** inside the assistant turn, before `<|eot_id|>`, so Llama's normal stop token still ends generation. The runtime strips the span before display.
- **Loss:** only on the span from `<user_synthetic>` through `</user_synthetic>`. Including the opening tag is what teaches spontaneous emission.
- **Data filters:** English, ≥3 messages (U1, A1, U2) for the MVP, deduplicated (conversations, and targets repeated across conversations except short replies), drop examples whose target user message is longer than ~256 tokens (avoids pasted blocks without rewriting text). Bot traffic and heavy users are kept; per-message language is flagged, not filtered. Details: [docs/data.md](docs/data.md).
- **Splits:** 80/10/10 by user (`hashed_ip`), done before extracting examples.
- **Inference safety:** user text is encoded with `split_special_tokens=True`, so only the model can produce the two tags.

## Data pipeline

Full description, counts and known problems: [docs/data.md](docs/data.md).

```bash
hf download allenai/WildChat-1M --repo-type dataset --revision 7d6490e462285cf85d91eabea0f9a954fbddcd1f \
    --include "data/train-00000-of-00014.parquet" --local-dir data/raw/wildchat
.venv/bin/python src/build_data.py --input "data/raw/wildchat/data/*.parquet" --out data/processed/dev
.venv/bin/python src/make_eval_subset.py --data data/processed/dev --per-category 200   # test_balanced.jsonl (826)
```

`src/build_data.py` writes `train/val/test.jsonl` (text, model-agnostic) and `stats.json`.
`src/examples.py` turns an example into `input_ids` + `labels` (loss only from `<user_synthetic>`
through `<|eot_id|>`); message content is encoded with `split_special_tokens=True` so pasted control
strings stay plain text.

Dev build from shard 0 of 14 (59,857 conversations, rebuilt 2026-12-05): 13,205 conversations kept → 41,396
examples (train 33,856 / val 3,680 / test 3,860), 4,450 users, 0 users in more than one split.
Dropped: 50% not English, 27% single exchange, 3,131 targets > 256 tokens, 813 targets repeated from
another conversation. 23% of examples had old turns removed to fit 2,048 tokens. Sequences: median
869 tokens; targets: median 14 tokens.

## Baselines (no training)

| ID | Condition |
|---|---|
| B0 | Original model, normal conversation |
| B1 | Original model, prompted to predict the next user message |
| B2 | Original model, continued after its native user-role header |
| B3 | Original model with the two new tokens, untrained (mean-initialized) |
| B4 | No model: the guess is the user's previous message (copy baseline) |
| E1 | Two trained tokens |

1B results on the balanced test subset (826 examples): no baseline starts a guess on its own
(every opener < 10⁻⁸); prompting (B1) gives empty guesses; the untrained tags (B3) never close; the
hand-inserted user header (B2) fits real replies best (NLL 4.20/token) but often writes like an
assistant. Details: [docs/baselines.md](docs/baselines.md).

## Training

`src/train.py` trains only the two tag rows (loss on the tag span only) and saves them as `rows.pt`.
GPU runs go on a rented cloud GPU (RunPod or Lambda): [docs/gpu_cloud.md](docs/gpu_cloud.md). A visual walk-through of the process:
[docs/training.html](docs/training.html).

1B result (E1, same 826 examples): after an answer the model opens the tag 99% of the time and closes and
stops 84%; reply NLL 2.69 vs B2's 4.20. But half the guesses copy the previous user message, and copying
it beats the model on word F1 (0.36 vs 0.28). Reproduced on the Mac (132 of 140 identical guesses). Sampled
guesses copy far less (13%) but are further from the real message (F1 0.19). Details: [docs/trained_tags.md](docs/trained_tags.md).

8B result (Llama 3 8B Instruct, 16,384 trained numbers, same data and settings): opens the tag 100%, closes
and stops 81%, reply NLL 2.32 (1B 2.69), greedy word F1 0.323 (1B 0.269). It copies the previous user message
less (45% vs 51%) and beats copying on corrections, new topics and short replies, but overall copying still
scores higher (0.363). Details: [docs/trained_tags_8b.md](docs/trained_tags_8b.md).

Old guesses are dropped from the context of later turns: keeping them makes the model repeat its own
first guess (83% of later guesses on the 1B) and lowers guess quality, more so on the 8B. Details: [docs/kept_guesses.md](docs/kept_guesses.md).

Experiment 5 (started): 24 designed conversations where we know whether the assistant misunderstood. On the
1B, how surprised the model is by the real reply flags that something unexpected happened, but does not tell a
misunderstanding apart from a harmless change of topic; its written guesses mostly repeat the request, so the
gap between guess and reply carries almost no information. On the 8B, the misunderstanding is *less* surprising
than the harmless topic change (22 of 24 conversations). The original, untrained models already show the
same separations, so this signal comes mostly from the language model, not from our tokens. Details:
[docs/controlled_scenarios.md](docs/controlled_scenarios.md).

## Reproducing the 1B results

Every 1B number in the docs comes from these commands, run from the project root after Setup. Dataset revision
and file checksum: [docs/data.md](docs/data.md). Greedy decoding; sampling uses seed 0.

| Step | Command | Where | Time | Output |
|---|---|---|---|---|
| 1. Data | the three commands under Data pipeline (download, build, balanced test subset) | Mac | ~1 min plus download | `data/processed/dev/` incl. `test_balanced.jsonl` |
| 2. Baselines B0–B3 | `.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl --out results/baselines_1b --gen-per-category 20` | Mac | 36 min | `results/baselines_1b/` → [baselines.md](docs/baselines.md) |
| 3. Training | `bash scripts/remote/run_1b.sh` (smoke test, training, E1), steps in [gpu_cloud.md](docs/gpu_cloud.md) | RunPod A40 | 61 min training | `checkpoints/1b-full/rows.pt` (in git), `results/e1_1b/` → [trained_tags.md](docs/trained_tags.md) |
| 4. Copy baseline B4 | `.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl --out results/copy_baseline_1b --conditions B4` | Mac | seconds | `results/copy_baseline_1b/` → [trained_tags.md](docs/trained_tags.md) |
| 5. E1 again, greedy + 5 samples | `.venv/bin/python evaluation/baselines.py --data data/processed/dev/test_balanced.jsonl --out results/e1_sampled_1b --conditions E1,B4 --rows checkpoints/1b-full/rows.pt --samples 5` | Mac | 21 min | `results/e1_sampled_1b/` → [trained_tags.md](docs/trained_tags.md) |
| 6. Kept guesses | `.venv/bin/python evaluation/keep_guesses.py --n 50 --out results/keep_guesses_1b` | Mac | 9 min | `results/keep_guesses_1b/` → [kept_guesses.md](docs/kept_guesses.md) |

Steps 4–6 need the data from step 1 and `checkpoints/1b-full/rows.pt`, which is kept in git (16 KB), so they
run without retraining. Step 4 needs no model at all.

## Reproducing the 8B results

All on a rented GPU (the 8B does not fit the Mac), after step 1 above and the GPU steps in
[gpu_cloud.md](docs/gpu_cloud.md): `bash scripts/remote/run_8b.sh` runs training, baselines B0–B3, E1 greedy +
5 samples with B4, and kept guesses. On 1× A40: 6.4 h training + ~45 min evaluations. Outputs:
`checkpoints/8b-full/rows.pt` (in git, 66 KB), `results/baselines_8b/`, `results/e1_sampled_8b/`,
`results/keep_guesses_8b/` → [trained_tags_8b.md](docs/trained_tags_8b.md).

## Related work to compare against

- Wang, Jiang, Linzen & Lake (2025), *Rapid Word Learning Through Meta In-Context Learning* (Minnow): training method.
- Naous et al. (2025), *Flipping the Dialogue: Training and Evaluating User Language Models* (Microsoft, UserLM-8b): Llama 3 8B trained on WildChat to generate user turns; natural strong baseline for prediction quality.

## Publishing obligations (Llama 3 license)

Model name must start with "Llama 3"; include the license, "Built with Meta Llama 3", and a NOTICE
file with Meta's attribution line.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
hf auth login   # account needs access to the meta-llama models above
```

## Layout

```
src/         model/tokenizer setup, data preparation, training, inference
data/        raw/ and processed/ (git-ignored, regenerated by scripts)
evaluation/  baseline and evaluation scripts
checkpoints/ trained rows (only {1b,8b}-full/{rows.pt,config.json,log.jsonl} are in git)
results/     experiment outputs
scripts/     chat.py (talk to the trained model); remote/ (GPU pod setup, sync, 1B run)
notebooks/   training.ipynb (step-by-step walk-through of training)
tests/       pipeline checks
docs/        data, one doc per experiment, GPU guide, training walk-through
```

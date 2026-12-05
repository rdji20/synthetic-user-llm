# synthetic-user-llm

Teaching a conversational LLM to anticipate the user's next message with two learned tokens.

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
| Hardware | MacBook M3 Pro 18 GB for development (1B); Lambda GPU for 8B |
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
hf download allenai/WildChat-1M --repo-type dataset --include "data/train-00000-of-00014.parquet" --local-dir data/raw/wildchat
.venv/bin/python src/build_data.py --input "data/raw/wildchat/data/*.parquet" --out data/processed/dev
```

`src/build_data.py` writes `train/val/test.jsonl` (text, model-agnostic) and `stats.json`.
`src/examples.py` turns an example into `input_ids` + `labels` (loss only from `<user_synthetic>`
through `<|eot_id|>`); message content is encoded with `split_special_tokens=True` so pasted control
strings stay plain text.

Dev build from shard 0 of 14 (59,857 conversations, 2026-12-02): 13,205 conversations kept → 42,209
examples (train 34,479 / val 3,768 / test 3,962), 4,450 users, 0 users in more than one split.
Dropped: 50% not English, 27% single exchange, 3,131 targets > 256 tokens. 23% of examples had old
turns removed to fit 2,048 tokens. Sequences: median 876 tokens; targets: median 14 tokens.

## Baselines (no training)

| ID | Condition |
|---|---|
| B0 | Original model, normal conversation |
| B1 | Original model, prompted to predict the next user message |
| B2 | Original model, continued after its native user-role header |
| B3 | Original model with the two new tokens, untrained (mean-initialized) |
| E1 | Two trained tokens |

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
results/     experiment outputs
tests/       pipeline checks
docs/        planning notes
```

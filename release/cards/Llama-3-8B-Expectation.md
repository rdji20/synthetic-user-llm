---
license: llama3
base_model: meta-llama/Meta-Llama-3-8B-Instruct
pipeline_tag: text-generation
tags:
  - llama-3
  - user-simulation
  - next-turn-prediction
  - special-tokens
  - research
---

# Llama-3-8B-Expectation

**Built with Meta Llama 3.**

Two trained special tokens that make Llama 3 8B Instruct write, after each of its answers, a hidden guess of what
the user will say next:

```
<assistant's answer> <user_synthetic> guess of the next user message </user_synthetic> <|eot_id|>
```

Only two token rows were trained: 16,384 numbers (two rows of the input embedding table and the same two rows of
the output table, 4,096 each). Everything else is the original Meta model, frozen. This repository holds only those
rows (64 KB) and a loader; the base model is downloaded from Meta's repository.

This is an **exploratory research release**, not a product. See the results and limits below before using it.

## Use

```python
# pip install torch transformers safetensors huggingface_hub   (and accept Meta's Llama 3 license on the Hub)
from huggingface_hub import hf_hub_download
import sys; sys.path.insert(0, hf_hub_download("rdji20/Llama-3-8B-Expectation", "expectation.py").rsplit("/", 1)[0])
from expectation import load, anticipate

tok, model = load("rdji20/Llama-3-8B-Expectation")
messages = [
    {"role": "user", "content": "What is LoRA?"},
    {"role": "assistant", "content": "LoRA is a technique for fine-tuning large models efficiently ..."},
]
print(anticipate(tok, model, messages))              # greedy guess of the user's next message
print(anticipate(tok, model, messages, sample=True))  # one sampled guess
```

- The tokens reuse two of Llama 3's reserved special-token slots: `<user_synthetic>` = id **128100**,
  `</user_synthetic>` = id **128101**. The stock tokenizer shows them as `<|reserved_special_token_...|>`.
- Conversations are formatted as in training: Llama 3 chat format **without a system message**, ending with the
  assistant's answer left open (no final `<|eot_id|>`). `expectation.encode_context` does this.
- About 8B parameters in bf16: about 16 GB of GPU memory.

## Training

- **Data:** WildChat-1M (English conversations), split by user so that no user appears in both training and test.
  Each example is a conversation up to an assistant answer, followed by the user's real next message as the target.
  33,856 training examples, 1 epoch, batch 8, learning rate 1e-3 (4,232 steps), one RunPod A40, 6.4 hours.
- **Objective:** ordinary next-token loss on `<user_synthetic>`, the user's next message, `</user_synthetic>` and
  `<|eot_id|>`, after the conversation. Only the two token rows receive updates; the tokens' rows start from the
  mean of the existing embeddings.
- The approach follows Minnow (Wang, Jiang, Linzen and Lake, 2025): learn new tokens while freezing the model.

## Results

On 140 held-out test conversations (20 in each of 7 categories of how users continue), the greedy guess was
compared with the user's real next message. "Original model" is the same untrained Llama 3 8B continuing the
conversation as the user; "copy" simply repeats the user's previous message.

| Measure | This model | Original model | Copy previous message |
|---|---|---|---|
| Word overlap (F1) | 0.32 | 0.16 | 0.36 |
| BERTScore (rescaled) | 0.24 | 0.01 | 0.29 |
| Language-model judge, 0–3 intention scale (140 examples) | **1.64** | 0.98 | 1.53 |
| Human rating, same scale (50 examples, one rater) | 1.52 | 1.04 | 1.76 |

- **The tokens clearly teach anticipation:** the guesses beat the untrained model on every measure.
- **The anticipation is modest:** about half of the guesses are rated as at least partly anticipating the user's
  intention (judge 53%, human 42%).
- **Against copying the previous message, it is a draw.** The model is better when the user moves on (short replies,
  follow-ups, new topics) and worse when the user repeats or rephrases. 45% of its guesses repeat the user's
  previous message.
- It opens the expectation token after every answer and closes it in 82% of cases.
- Its surprise at the real reply separates expected from unexpected replies in designed conversations, but the
  untrained model shows the same separation; the tokens add little to that signal.

Full write-ups (methods, all numbers, what did not work): https://github.com/rdji20/synthetic-user-llm

## Limits

- English only; WildChat users and topics; greedy guesses evaluated.
- Guesses often repeat the user's last message.
- Evaluation is small: 140 examples, human ratings on 50 by one rater.
- Not intended to make decisions about real users.

## License

This repository contains material derived from Meta Llama 3 and is distributed under the
[Meta Llama 3 Community License](LICENSE) (see also [NOTICE](NOTICE) and the [Acceptable Use Policy](USE_POLICY.md)).
Use requires access to the base model under Meta's terms.

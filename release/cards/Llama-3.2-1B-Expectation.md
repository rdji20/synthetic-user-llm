---
license: llama3.2
base_model: meta-llama/Llama-3.2-1B-Instruct
pipeline_tag: text-generation
tags:
  - llama-3.2
  - user-simulation
  - next-turn-prediction
  - special-tokens
  - research
---

# Llama-3.2-1B-Expectation

**Built with Llama.**

Two trained special tokens that make Llama 3.2 1B Instruct write, after each of its answers, a hidden guess of what
the user will say next:

```
<assistant's answer> <user_synthetic> guess of the next user message </user_synthetic> <|eot_id|>
```

Only two token rows were trained: 4,096 numbers (two rows of the embedding table, 2,048 each; this model's input
and output tables are shared). Everything else is the original Meta model, frozen. This repository holds only those
rows (16 KB) and a loader; the base model is downloaded from Meta's repository.

This is an **exploratory research release**, not a product. See the results and limits below before using it. A
larger version: [rdji20/Llama-3-8B-Expectation](https://huggingface.co/rdji20/Llama-3-8B-Expectation).

## Use

```python
# pip install torch transformers safetensors huggingface_hub   (and accept Meta's Llama 3.2 license on the Hub)
from huggingface_hub import hf_hub_download
import sys; sys.path.insert(0, hf_hub_download("rdji20/Llama-3.2-1B-Expectation", "expectation.py").rsplit("/", 1)[0])
from expectation import load, anticipate

tok, model = load("rdji20/Llama-3.2-1B-Expectation")
messages = [
    {"role": "user", "content": "What is LoRA?"},
    {"role": "assistant", "content": (
        "LoRA (Low-Rank Adaptation) is a technique for fine-tuning large language models efficiently. Instead of "
        "updating all the weights, it freezes the original model and adds small trainable low-rank matrices to some "
        "layers. This cuts the number of trainable parameters dramatically, so fine-tuning needs much less memory "
        "and compute.")},
]
print(anticipate(tok, model, messages))   # -> 'What is LoRA?'
```

The output above is real (greedy, on Apple silicon), and typical of this model's main weakness: it often guesses
that the user will repeat their previous message. `anticipate` returns `None` when the model does not open the
expectation token, which happens after about 1% of answers.

- The tokens reuse two of Llama 3.2's reserved special-token slots: `<user_synthetic>` = id **128100**,
  `</user_synthetic>` = id **128101**. The stock tokenizer shows them as `<|reserved_special_token_...|>`.
- Conversations are formatted as in training: Llama 3 chat format **without a system message**, ending with the
  assistant's answer left open (no final `<|eot_id|>`). `expectation.encode_context` does this.
- Runs on a laptop (tested on Apple silicon with `mps`).

## Training

- **Data:** WildChat-1M (English conversations), split by user so that no user appears in both training and test.
  Each example is a conversation up to an assistant answer, followed by the user's real next message as the target.
  33,856 training examples, 1 epoch, batch 8, learning rate 1e-3 (4,232 steps).
- **Objective:** ordinary next-token loss on `<user_synthetic>`, the user's next message, `</user_synthetic>` and
  `<|eot_id|>`, after the conversation. Only the two token rows receive updates.
- The approach follows Minnow (Wang, Jiang, Linzen and Lake, 2025): learn new tokens while freezing the model.

## Results

On 140 held-out test conversations, the greedy guess was compared with the user's real next message. "Original
model" is the same untrained Llama 3.2 1B continuing the conversation as the user; "copy" repeats the user's
previous message.

| Measure | This model | Original model | Copy previous message |
|---|---|---|---|
| Word overlap (F1) | 0.27 | 0.11 | 0.36 |
| BERTScore (rescaled) | 0.19 | −0.07 | 0.29 |
| Language-model judge, 0–3 intention scale (140 examples) | 1.40 | not rated | 1.53 |
| Human rating, same scale (50 examples, one rater) | 1.58 | not rated | 1.76 |

- The tokens clearly beat the untrained model, but the guesses do not beat simply copying the previous message;
  51% of them are such a copy.
- It opens the expectation token after 99% of answers and closes it in 84%.
- The 8B version anticipates somewhat better by most measures.

Full write-ups: https://github.com/rdji20/synthetic-user-llm

## Limits

- English only; WildChat users and topics; greedy guesses evaluated.
- Small evaluation: 140 examples, human ratings on 50 by one rater.
- Not intended to make decisions about real users.

## License

This repository contains material derived from Llama 3.2 and is distributed under the
[Llama 3.2 Community License](LICENSE) (see also [NOTICE](NOTICE) and the [Acceptable Use Policy](USE_POLICY.md)).
Use requires access to the base model under Meta's terms.

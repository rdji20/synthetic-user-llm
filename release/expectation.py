"""Load Llama with the two trained expectation tokens and let it anticipate the next user message.

Only two token rows were trained (ids 128100 and 128101, two of Llama 3's reserved special tokens); everything
else is the original Meta model. This file downloads the original model, writes the two trained rows into it,
and formats conversations exactly as in training.

    from expectation import load, anticipate
    tok, model = load("rdji20/Llama-3.2-1B-Expectation")       # or a local folder with rows.safetensors
    messages = [{"role": "user", "content": "What is LoRA?"},
                {"role": "assistant", "content": "LoRA is a way to fine-tune large models cheaply ..."}]
    print(anticipate(tok, model, messages))                  # the model's guess of the user's next message

Needs: torch, transformers, safetensors, huggingface_hub, and access to the gated Meta Llama base model.
Source and evaluation: https://github.com/rdji20/synthetic-user-llm
"""

import json
import os

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

OPEN_ID, CLOSE_ID = 128100, 128101   # shown in decoded text as <|reserved_special_token_...|>


def _file(repo_or_dir: str, name: str) -> str:
    if os.path.isdir(repo_or_dir):
        return os.path.join(repo_or_dir, name)
    return hf_hub_download(repo_or_dir, name)


def load(repo_or_dir: str, device: str | None = None, dtype=torch.bfloat16):
    """Return (tokenizer, model): the original Llama model with the two trained rows written in."""
    cfg = json.load(open(_file(repo_or_dir, "config.json")))
    rows = load_file(_file(repo_or_dir, "rows.safetensors"))
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=dtype)
    write_rows(model, rows, cfg["token_ids"])
    return tok, model.to(device).eval()


@torch.no_grad()
def write_rows(model, rows: dict, token_ids: list[int]) -> None:
    """Put the trained rows into the model's embedding table (and output table, if it has its own)."""
    ids = torch.tensor(token_ids)
    w_in = model.get_input_embeddings().weight
    w_in[ids] = rows["embed_tokens"].to(w_in)
    w_out = model.get_output_embeddings().weight
    if w_out.data_ptr() != w_in.data_ptr():   # untied (Llama 3 8B): the output rows were trained too
        w_out[ids] = rows["lm_head"].to(w_out)


def _text(tok, s: str) -> list[int]:
    return tok(s, add_special_tokens=False, split_special_tokens=True)["input_ids"]


def _header(tok, role: str) -> list[int]:
    ids = tok.convert_tokens_to_ids
    return [ids("<|start_header_id|>")] + _text(tok, role) + [ids("<|end_header_id|>")] + _text(tok, "\n\n")


def encode_context(tok, messages: list[dict]) -> list[int]:
    """The conversation as in training: Llama 3 chat format without a system message, ending with the
    assistant's answer left open (no final <|eot_id|>). The model then writes the expectation tokens."""
    assert messages and messages[-1]["role"] == "assistant", "the conversation must end with the assistant's answer"
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    ids = [tok.convert_tokens_to_ids("<|begin_of_text|>")]
    for i, m in enumerate(messages):
        ids += _header(tok, m["role"]) + _text(tok, m["content"].strip())
        if i < len(messages) - 1:
            ids.append(eot)
    return ids


@torch.no_grad()
def anticipate(tok, model, messages: list[dict], max_new_tokens: int = 67, sample: bool = False,
               temperature: float = 1.0, top_p: float = 0.95) -> str | None:
    """The model's guess of the next user message, or None if it did not open the expectation token.

    Greedy by default (what the evaluation reports); sample=True draws one guess instead."""
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    x = torch.tensor([encode_context(tok, messages)], device=model.device)
    kw = dict(do_sample=True, temperature=temperature, top_p=top_p) if sample else \
        dict(do_sample=False, temperature=None, top_p=None)
    new = model.generate(x, max_new_tokens=max_new_tokens, pad_token_id=eot, eos_token_id=[eot], **kw)[0, x.shape[1]:].tolist()
    if not new or new[0] != OPEN_ID:
        return None
    end = new.index(CLOSE_ID) if CLOSE_ID in new else next((i for i, t in enumerate(new) if t == eot), len(new))
    return tok.decode(new[1:end], skip_special_tokens=False).strip()

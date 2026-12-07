"""Tokenizer and model setup for Minnow-style selective token training.

1. Rename two reserved Llama 3 special-token slots to our tags (no vocabulary resize).
2. Initialize both tokens' input (and, if separate, output) embedding rows to the mean of the
   regular vocabulary rows, as in Minnow (Wang, Jiang, Linzen & Lake, 2025).
3. Freeze every parameter except those rows, via PEFT TrainableTokens.

Pitfall (verified 2026-12-02): with untied embeddings (Llama 3 8B), PEFT's default only trains the
*input* rows, so the model could read the tags but never learn to emit them. For untied models we
target both `embed_tokens` and `lm_head`; on tied models (Llama 3.2 1B) only `embed_tokens`, and PEFT
uses the same delta for the output side. tests/test_tokens.py checks both cases.
"""

import json
import tempfile
from pathlib import Path

import torch
from peft import TrainableTokensConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import config

NEW_TOKENS = {config.USER_SYN_OPEN_ID: config.USER_SYN_OPEN, config.USER_SYN_CLOSE_ID: config.USER_SYN_CLOSE}
REGULAR_VOCAB_SIZE = 128000  # ids >= this are Llama 3 special/reserved tokens


def build_tokenizer(model_id: str, save_dir: str | None = None):
    """Load the model's tokenizer with our two tags in place of two reserved slots."""
    tok = AutoTokenizer.from_pretrained(model_id)
    work = Path(save_dir) if save_dir else Path(tempfile.mkdtemp())
    tok.save_pretrained(work)

    path = work / "tokenizer.json"
    tj = json.loads(path.read_text())
    found = set()
    for entry in tj["added_tokens"]:
        if entry["id"] in NEW_TOKENS:
            if "reserved_special_token" not in entry["content"]:
                raise ValueError(f"slot {entry['id']} is not a reserved token: {entry['content']!r}")
            entry["content"] = NEW_TOKENS[entry["id"]]
            found.add(entry["id"])
    if found != set(NEW_TOKENS):
        raise ValueError(f"reserved slots not found in tokenizer.json: {set(NEW_TOKENS) - found}")
    path.write_text(json.dumps(tj, ensure_ascii=False))

    tok = AutoTokenizer.from_pretrained(work)
    for tid, text in NEW_TOKENS.items():
        assert tok.convert_tokens_to_ids(text) == tid, (text, tid)
    return tok


def _tied(model) -> bool:
    return model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()


@torch.no_grad()
def init_new_token_rows(model):
    """Set the new tokens' rows to the mean of the regular-vocabulary rows (Minnow's initialization).

    Reserved rows are excluded from the mean: they were never trained in Llama 3.
    """
    ids = list(NEW_TOKENS)
    tables = [model.get_input_embeddings().weight]
    if not _tied(model):
        tables.append(model.get_output_embeddings().weight)
    for w in tables:
        mean = w[:REGULAR_VOCAB_SIZE].float().mean(dim=0)
        w[ids] = mean.to(w.dtype)


def make_token_trainable(model):
    """Wrap the model so only the new tokens' embedding rows receive updates."""
    # Tied (1B): target only embed_tokens; PEFT reuses the same delta for the output side.
    # Targeting lm_head too on a tied model triggers a PEFT warning that the adapters are not tied.
    targets = ["embed_tokens"] if _tied(model) else ["embed_tokens", "lm_head"]
    cfg = TrainableTokensConfig(token_indices=list(NEW_TOKENS), target_modules=targets)
    return get_peft_model(model, cfg)


def expected_trainable(model) -> int:
    d = model.config.hidden_size
    return len(NEW_TOKENS) * d * (1 if _tied(model) else 2)


def load(model_id: str, device: str = "mps", dtype=torch.bfloat16, init: bool = True, trainable: bool = True):
    """Tokenizer + model ready for selective token training.

    init=False keeps the original (untrained reserved) rows; used only for diagnostics.
    For baseline B3 use init=True, trainable=False: new tokens present, mean-initialized, untrained.
    """
    tok = build_tokenizer(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    n_expected = expected_trainable(model)
    if init:
        init_new_token_rows(model)
    if trainable:
        model = make_token_trainable(model)
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n != n_expected:
            raise RuntimeError(f"expected {n_expected} trainable parameters, got {n}")
    return tok, model.to(device)


# ---------- trained rows: fp32 master copy, save, load ----------

def _token_layers(model):
    """PEFT TrainableTokens layers that own their values ({'embed_tokens': layer, 'lm_head': layer})."""
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer

    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, TrainableTokensLayer) and not mod.tied_adapter:
            key = "lm_head" if "lm_head" in name else "embed_tokens"
            out[key] = mod
    return out


def keep_rows_in_fp32(model):
    """Store the trainable rows in float32 while the rest of the model stays bf16.

    PEFT casts them to the weight dtype in the forward pass, so gradients and Adam updates happen in
    fp32. Without this, small updates to bf16 values (~3 significant digits) get rounded away.
    """
    for layer in _token_layers(model).values():
        for p in layer.trainable_tokens_delta.values():
            p.data = p.data.float()


def trained_rows(model) -> dict:
    """The current values of the two tag rows, per table, as fp32 CPU tensors (what a checkpoint stores)."""
    return {k: layer.trainable_tokens_delta["default"].detach().float().cpu().clone()
            for k, layer in _token_layers(model).items()}


@torch.no_grad()
def set_rows(model, rows: dict):
    """Write saved tag rows into a plain (non-PEFT) model: the trained model, ready for inference."""
    ids = torch.tensor(list(NEW_TOKENS))
    w_in = model.get_input_embeddings().weight
    w_in[ids] = rows["embed_tokens"].to(w_in)
    if not _tied(model):
        w_out = model.get_output_embeddings().weight
        w_out[ids] = rows["lm_head"].to(w_out)

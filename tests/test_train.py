"""Checks for the training loop (src/train.py) and saving/loading the trained rows."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import config
import train
from examples import IGNORE, Encoder
from model import (NEW_TOKENS, build_tokenizer, init_new_token_rows, keep_rows_in_fp32,
                   make_token_trainable, set_rows, trained_rows)

ENC = Encoder(build_tokenizer(config.MODELS["dev"]))
EXS = [
    {"context": [{"role": "user", "content": "What is LoRA?"}, {"role": "assistant", "content": "A method."}],
     "target": "How does it save memory?"},
    {"context": [{"role": "user", "content": "Write a long poem about the sea and the sky please"},
                 {"role": "assistant", "content": "The sea is wide, the sky is high, and so on for a while."}],
     "target": "more"},
]


def tiny(tied, seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=128256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tied)
    return LlamaForCausalLM(cfg)


def reference_loss(model, encoded):
    """Plain per-example loss with full logits and no padding: what the batched version must equal."""
    num, den = 0.0, 0
    for e in encoded:
        x = torch.tensor([e["input_ids"]])
        y = torch.tensor([e["labels"]])
        logits = model(input_ids=x).logits[0, :-1].float()
        tgt = y[0, 1:]
        lp = torch.log_softmax(logits, -1).gather(1, tgt.clamp(min=0)[:, None])[:, 0]
        m = tgt != IGNORE
        num += -(lp * m).sum().item()
        den += m.sum().item()
    return num / den


@pytest.mark.parametrize("tied", [True, False])
def test_batched_left_padded_loss_equals_reference(tied):
    m = tiny(tied).eval()
    encoded = [ENC.encode(x) for x in EXS]
    batch = train.collate(encoded, ENC.eot, "cpu")
    with torch.no_grad():
        loss, stats = train.forward_loss(m, *batch, ENC.open, ENC.close)
    assert loss.item() == pytest.approx(reference_loss(m, encoded), rel=1e-4)
    assert 0 <= stats["p_open"] <= 1 and 0 <= stats["p_close"] <= 1


@pytest.mark.parametrize("tied", [True, False])
def test_saved_rows_reproduce_trained_model(tied):
    """Train a few steps, save only the rows, load them into a fresh model: same outputs."""
    m = tiny(tied)
    init_new_token_rows(m)
    pm = make_token_trainable(m)
    keep_rows_in_fp32(pm)
    params = [p for p in pm.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    encoded = [ENC.encode(x) for x in EXS]
    batch = train.collate(encoded, ENC.eot, "cpu")
    first = None
    for _ in range(5):
        loss, _ = train.forward_loss(pm, *batch, ENC.open, ENC.close)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < first, "loss should go down on a tiny overfit"

    rows = trained_rows(pm)
    assert set(rows) == ({"embed_tokens"} if tied else {"embed_tokens", "lm_head"})
    fresh = tiny(tied)
    set_rows(fresh, rows)
    x = torch.tensor([encoded[0]["input_ids"]])
    pm.eval()
    with torch.no_grad():
        assert torch.allclose(pm(input_ids=x).logits, fresh(input_ids=x).logits, atol=1e-5)
    # everything except the two rows is still the original model
    orig = tiny(tied)
    ids = list(NEW_TOKENS)
    keep = torch.ones(128256, dtype=torch.bool)
    keep[ids] = False
    assert torch.equal(fresh.get_input_embeddings().weight[keep], orig.get_input_embeddings().weight[keep])

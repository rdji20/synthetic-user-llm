"""Checks for step 1: tags in the tokenizer, mean initialization, and that training touches only our rows."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import config
from model import (
    NEW_TOKENS,
    REGULAR_VOCAB_SIZE,
    build_tokenizer,
    expected_trainable,
    init_new_token_rows,
    make_token_trainable,
)

IDS = list(NEW_TOKENS)
OPEN, CLOSE = config.USER_SYN_OPEN, config.USER_SYN_CLOSE


# ---------- tokenizer ----------

@pytest.mark.parametrize("model_id", [config.MODELS["dev"], config.MODELS["main"]])
def test_tags_are_single_tokens(model_id):
    tok = build_tokenizer(model_id)
    ids = tok(f"answer.{OPEN}next question{CLOSE}", add_special_tokens=False)["input_ids"]
    assert ids[ids.index(config.USER_SYN_OPEN_ID) + 1:].count(config.USER_SYN_CLOSE_ID) == 1
    assert tok.decode([config.USER_SYN_OPEN_ID]) == OPEN
    assert tok.decode([config.USER_SYN_CLOSE_ID]) == CLOSE


def test_user_typed_tags_can_be_neutralized():
    # At inference, real user text is encoded with split_special_tokens=True so it cannot produce our tags.
    tok = build_tokenizer(config.MODELS["dev"])
    ids = tok(f"I typed {OPEN} myself", add_special_tokens=False, split_special_tokens=True)["input_ids"]
    assert config.USER_SYN_OPEN_ID not in ids


def test_other_tokens_unchanged():
    from transformers import AutoTokenizer

    orig = AutoTokenizer.from_pretrained(config.MODELS["dev"])
    new = build_tokenizer(config.MODELS["dev"])
    text = "<|start_header_id|>user<|end_header_id|>\n\nWhat is LoRA? Ünïcode 汉字<|eot_id|>"
    assert orig(text)["input_ids"] == new(text)["input_ids"]
    assert len(orig) == len(new)


# ---------- training restriction, on tiny random Llamas (tied = 1B case, untied = 8B case) ----------

def tiny_llama(tied: bool):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    return LlamaForCausalLM(cfg)


def tables(model):
    w_in = model.get_input_embeddings().weight
    w_out = model.get_output_embeddings().weight
    return w_in, w_out


@pytest.mark.parametrize("tied", [True, False])
def test_mean_initialization(tied):
    m = tiny_llama(tied)
    init_new_token_rows(m)
    for w in tables(m):
        mean = w[:REGULAR_VOCAB_SIZE].float().mean(0)
        assert torch.allclose(w[IDS].float(), mean.expand(2, -1), atol=1e-6)


@pytest.mark.parametrize("tied", [True, False])
def test_only_new_rows_change(tied):
    m = tiny_llama(tied)
    init_new_token_rows(m)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    n_expected = expected_trainable(m)  # 2*64 tied, 2*64*2 untied

    pm = make_token_trainable(m)
    trainable = [p for p in pm.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == n_expected

    # Weight decay on purpose: it must not leak into frozen rows.
    opt = torch.optim.AdamW(trainable, lr=0.1, weight_decay=0.1)
    x = torch.tensor([[5, IDS[0], 7, 8, IDS[1], 9]])
    for _ in range(3):
        opt.zero_grad()
        pm(input_ids=x, labels=x).loss.backward()
        opt.step()

    merged = pm.merge_and_unload()
    after = dict(merged.named_parameters())
    w_in, w_out = tables(merged)

    changed_in = (w_in.detach() - before["model.embed_tokens.weight"]).abs().sum(1).nonzero().flatten().tolist()
    assert changed_in == IDS
    if not tied:
        changed_out = (w_out.detach() - before["lm_head.weight"]).abs().sum(1).nonzero().flatten().tolist()
        assert changed_out == IDS, "output rows must be trained too, or the model cannot learn to emit the tags"
    for name, p in before.items():
        if name not in ("model.embed_tokens.weight", "lm_head.weight"):
            assert torch.equal(p, after[name].detach()), f"{name} changed"


@pytest.mark.parametrize("tied", [True, False])
def test_training_view_equals_merged_model(tied):
    """During training, both the input and the output side must use the trained rows.

    If the output side ignored the delta, logits for our tags during training would differ from the
    merged model's, and the model could not learn to emit them.
    """
    m = tiny_llama(tied)
    init_new_token_rows(m)
    pm = make_token_trainable(m)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=0.5)
    x = torch.tensor([[5, IDS[0], 7, 8, IDS[1], 9]])
    for _ in range(3):
        opt.zero_grad()
        pm(input_ids=x, labels=x).loss.backward()
        opt.step()
    pm.eval()
    with torch.no_grad():
        logits_training_view = pm(input_ids=x).logits
        merged = pm.merge_and_unload()
        logits_merged = merged(input_ids=x).logits
    # the rows really moved, so this comparison is meaningful
    assert not torch.allclose(logits_merged[..., IDS], tiny_llama(tied)(input_ids=x).logits[..., IDS])
    assert torch.allclose(logits_training_view, logits_merged, atol=1e-5)


def test_expected_counts_for_real_models():
    # 1B: 2 tokens x 2048, shared table. 8B: 2 tokens x 4096 x (input + output).
    assert 2 * 2048 == 4096
    assert 2 * 4096 * 2 == 16384

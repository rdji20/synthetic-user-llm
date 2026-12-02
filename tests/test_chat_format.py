from transformers import AutoTokenizer

import config
from chat_format import render_conversation

CONV = [
    {"role": "user", "content": "  What is LoRA?\n"},
    {"role": "assistant", "content": "A parameter-efficient fine-tuning method."},
    {"role": "user", "content": "How does it differ from full fine-tuning?"},
]


def test_matches_llama3_8b_template():
    tok = AutoTokenizer.from_pretrained(config.MODELS["main"])
    for gen in (False, True):
        expected = tok.apply_chat_template(CONV, tokenize=False, add_generation_prompt=gen)
        assert render_conversation(CONV, add_generation_prompt=gen) == expected


def test_no_date_system_header():
    text = render_conversation(CONV)
    assert "Today Date" not in text and "Cutting Knowledge" not in text
    assert "system" not in text


def test_llama32_template_differs_only_by_system_header():
    # Documents what we are removing: the 3.2 template = our format + an injected dated system message.
    tok = AutoTokenizer.from_pretrained(config.MODELS["dev"])
    templ = tok.apply_chat_template(CONV, tokenize=False)
    assert "Today Date" in templ
    ours = render_conversation(CONV)
    sys_end = templ.index("<|eot_id|>") + len("<|eot_id|>")
    assert "<|begin_of_text|>" + templ[sys_end:] == ours

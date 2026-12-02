"""Render conversations in the Llama 3 chat format ourselves, identically for every model.

Why not `tokenizer.apply_chat_template`? Llama 3.1/3.2 templates silently add a system message with
"Cutting Knowledge Date" and *today's* date, while Llama 3 8B's template adds nothing. Using the
templates would make the training data depend on the day it was built and differ between the 1B
(development) and 8B (main) models. This module produces the Llama 3 8B format, with no system header,
for all of them. tests/test_chat_format.py checks it matches the 8B template exactly.
"""

BOT = "<|begin_of_text|>"
EOT = "<|eot_id|>"


def header(role: str) -> str:
    return f"<|start_header_id|>{role}<|end_header_id|>\n\n"


def render_message(role: str, content: str) -> str:
    # Llama 3's template trims message content.
    return header(role) + content.strip() + EOT


def render_conversation(messages, add_generation_prompt: bool = False) -> str:
    """messages: list of {"role": "user"|"assistant"|"system", "content": str}."""
    text = BOT + "".join(render_message(m["role"], m["content"]) for m in messages)
    if add_generation_prompt:
        text += header("assistant")
    return text

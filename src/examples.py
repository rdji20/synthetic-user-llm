"""Turn one example (conversation so far + the real next user message) into model input and labels.

Training sequence (Llama 3 format, no system header):

    <|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nU1<|eot_id|>
    <|start_header_id|>assistant<|end_header_id|>\n\nA1<user_synthetic>U2</user_synthetic><|eot_id|>
                                                      └────────────── loss ──────────────────┘

Only the part from <user_synthetic> through <|eot_id|> counts in the loss (labels = -100 elsewhere).

Message *content* is tokenized with split_special_tokens=True: WildChat users sometimes paste strings
like "<|eot_id|>", which must stay plain text instead of becoming control tokens. Only the structure
we build ourselves uses control-token IDs.
"""

import config

IGNORE = -100


class Encoder:
    def __init__(self, tok):
        self.tok = tok
        ids = tok.convert_tokens_to_ids
        self.bos = ids("<|begin_of_text|>")
        self.start_header = ids("<|start_header_id|>")
        self.end_header = ids("<|end_header_id|>")
        self.eot = ids("<|eot_id|>")
        self.open = config.USER_SYN_OPEN_ID
        self.close = config.USER_SYN_CLOSE_ID
        assert ids(config.USER_SYN_OPEN) == self.open and ids(config.USER_SYN_CLOSE) == self.close, (
            "tokenizer does not have the synthetic-user tags; build it with model.build_tokenizer"
        )
        self.newlines = self.text("\n\n")

    def text(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False, split_special_tokens=True)["input_ids"]

    def header(self, role: str) -> list[int]:
        return [self.start_header] + self.text(role) + [self.end_header] + self.newlines

    def message(self, role: str, content: str, close: bool = True) -> list[int]:
        ids = self.header(role) + self.text(content.strip())
        return ids + [self.eot] if close else ids

    def context(self, messages) -> list[int]:
        """Conversation up to and including the last assistant message, left open (no final <|eot_id|>)."""
        assert messages and messages[-1]["role"] == "assistant", "context must end with the assistant turn"
        ids = [self.bos]
        for m in messages[:-1]:
            ids += self.message(m["role"], m["content"])
        last = messages[-1]
        return ids + self.message(last["role"], last["content"], close=False)

    def target(self, user_text: str) -> list[int]:
        return [self.open] + self.text(user_text.strip()) + [self.close, self.eot]

    def encode(self, example) -> dict:
        ctx = self.context(example["context"])
        tgt = self.target(example["target"])
        return {"input_ids": ctx + tgt, "labels": [IGNORE] * len(ctx) + tgt}

    def message_cost(self, role: str, content: str) -> int:
        """Tokens one complete message takes in the sequence (header + content + eot)."""
        return len(self.message(role, content))

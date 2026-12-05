"""Rule-based category of the real next user message, relative to the conversation before it.

Used ONLY as evaluation metadata (per-category reporting, balanced test subset). Never part of the
model's input or loss. Rules are approximate; see docs/data.md for their known error rate.

Categories (checked in this order, first match wins):
    exact_repeat   the user re-sent the previous user message unchanged
    rephrase       the previous user message re-sent with edits / rephrased (high word overlap)
    short_reply    "more", "continue", "thanks", "ok", "try again"...
    correction     the user says the assistant got it wrong / clarifies what they meant
    code           the message contains pasted code
    new_topic      little overlap with the previous user message and the answer
    follow_up      everything else
"""

import re

CATEGORIES = ("exact_repeat", "rephrase", "short_reply", "correction", "code", "new_topic", "follow_up")

_SHORT = re.compile(
    r"^(please )?(continue|go on|keep going|more|more please|please more|give me more|next|and\??|then\??|"
    r"go ahead|try again|again|yes|yeah|yep|yes please|ok(ay)?|sure|thanks?( you)?( so much)?|thx|ty|"
    r"great|nice|cool|perfect|good|no|nope|done)[.!? ]*$",
    re.I,
)
_CORRECTION = re.compile(
    r"(^\s*(no|nope)\b[,.!]?)|\b(not what i|i meant|i mean\b|that'?s (wrong|not)|this is wrong|is wrong|"
    r"incorrect|you (didn'?t|forgot|missed|misunderstood)|i (said|asked)|but i (want|need)|"
    r"try again but|actually\b)",
    re.I,
)
_CODE_LINE = re.compile(
    r"^\s*(def |class \w+\s*[:({]|import \w|from [\w.]+ import|#include|(public|private|protected|static) \w|"
    r"function\b|const \w+\s*=|let \w+\s*=|var \w+\s*=|<\/?[a-z][\w-]*[ >]|[}{]\s*$|.*;\s*$)",
    re.I | re.M,
)
_WORD = re.compile(r"[a-z0-9']+")


def _words(s: str) -> set:
    return set(_WORD.findall(s.lower()))


def _jaccard(a: str, b: str) -> float:
    a, b = _words(a), _words(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def _coverage(a: str, b: str) -> float:
    """Share of a's words that also appear in b."""
    a, b = _words(a), _words(b)
    return len(a & b) / len(a) if a else 0.0


def categorize(context, target: str) -> str:
    tgt = target.strip()
    prev_user = next(m["content"] for m in reversed(context) if m["role"] == "user").strip()
    answer = context[-1]["content"]

    if tgt == prev_user:
        return "exact_repeat"
    if len(_words(tgt)) >= 3 and _jaccard(tgt[:3000], prev_user[:3000]) >= 0.6:
        return "rephrase"
    if _SHORT.match(tgt):
        return "short_reply"
    if _CORRECTION.search(tgt[:300]):
        return "correction"
    if "```" in tgt or len(_CODE_LINE.findall(tgt)) >= 2:
        return "code"
    if len(_words(tgt)) >= 4 and max(_coverage(tgt, prev_user), _coverage(tgt, answer)) < 0.1:
        return "new_topic"
    return "follow_up"

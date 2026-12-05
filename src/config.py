"""Single source of truth for names and IDs used across the project."""

# The two learned tokens. Every script reads these constants; never hardcode the strings elsewhere.
USER_SYN_OPEN = "<user_synthetic>"
USER_SYN_CLOSE = "</user_synthetic>"

# Minnow-style: reuse two reserved Llama 3 special-token slots instead of resizing the embeddings.
# Both IDs are "<|reserved_special_token_N|>" in Llama 3, 3.1 and 3.2 (checked 2026-12-01: 248 slots
# are reserved in all three). Mid-range IDs avoid the ends of the range, which some tools use for padding.
USER_SYN_OPEN_ID = 128100
USER_SYN_CLOSE_ID = 128101

MODELS = {
    "dev": "meta-llama/Llama-3.2-1B-Instruct",       # Mac; tied input/output embeddings
    "main": "meta-llama/Meta-Llama-3-8B-Instruct",   # Lambda; same family as Minnow; untied
    "alt": "meta-llama/Llama-3.1-8B-Instruct",       # fallback / second model; untied
}

DATASET = "allenai/WildChat-1M"

# Data filters (MVP defaults; see README "Design defaults")
MIN_MESSAGES = 3            # U1, A1, U2
MAX_TARGET_TOKENS = 256     # drop examples whose next user message is longer (pasted blocks)
MAX_SEQ_TOKENS = 2048       # whole training sequence; older turns are dropped (in user+assistant pairs) to fit
REPEAT_EXEMPT_MAX_WORDS = 5   # targets of <= 5 words are never deduplicated across conversations
LANGUAGE = "English"
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)  # train / val / test, split by hashed_ip
SEED = 0

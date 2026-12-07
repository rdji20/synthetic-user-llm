"""Chat with the trained 1B model and see its hidden guess of your next message.

After every answer the model writes <user_synthetic> guess </user_synthetic> on its own; this script shows
that guess (normally hidden), plus a few sampled alternatives. When you type your next message, it shows how
close the guess was.

Usage (from the project root, on the Mac):
    .venv/bin/python scripts/chat.py                     # trained rows from checkpoints/1b-full/rows.pt
    .venv/bin/python scripts/chat.py --samples 0         # only the most likely guess (faster)
Commands while chatting: "reset" starts a new conversation, "quit" (or an empty line) exits.
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evaluation")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

import config  # noqa: E402
from baselines import word_f1  # noqa: E402
from examples import Encoder  # noqa: E402
from model import build_tokenizer, set_rows  # noqa: E402

hf_logging.set_verbosity_error()
GREY, BLUE, GREEN, BOLD, END = "\033[90m", "\033[94m", "\033[92m", "\033[1m", "\033[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODELS["dev"])
    ap.add_argument("--rows", default=str(ROOT / "checkpoints/1b-full/rows.pt"))
    ap.add_argument("--samples", type=int, default=3, help="extra sampled guesses to show (0 = none)")
    ap.add_argument("--max-answer", type=int, default=700, help="max tokens for the assistant's answer")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"{GREY}loading {args.model} + trained tag rows ({args.rows}) on {device}...{END}")
    tok = build_tokenizer(args.model)
    enc = Encoder(tok)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    set_rows(model, torch.load(args.rows))
    model = model.to(device).eval()
    print(f"{GREY}ready. Type a message. 'reset' = new conversation, 'quit' = exit.{END}\n")

    history, last_guess = [], None
    while True:
        try:
            text = input(f"{BOLD}you>{END} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("", "quit", "exit"):
            break
        if text.lower() == "reset":
            history, last_guess = [], None
            print(f"{GREY}(new conversation){END}\n")
            continue

        if last_guess is not None:
            print(f"{GREY}   the model had guessed: {last_guess!r}  ->  word overlap with what you typed: "
                  f"{word_f1(last_guess, text):.2f}{END}")
        history.append({"role": "user", "content": text})

        # 1) the assistant answers; the trained model continues by itself into <user_synthetic> ... </user_synthetic>
        ids = [enc.bos] + sum((enc.message(m["role"], m["content"]) for m in history), []) + enc.header("assistant")
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            new = model.generate(x, max_new_tokens=args.max_answer + 70, do_sample=False, temperature=None, top_p=None,
                                 pad_token_id=enc.eot, eos_token_id=[enc.eot])[0, len(ids):].tolist()

        if enc.open in new:
            cut = new.index(enc.open)
            answer_ids, rest = new[:cut], new[cut + 1:]
            closed = enc.close in rest
            guess = tok.decode(rest[:rest.index(enc.close)] if closed else [t for t in rest if t != enc.eot]).strip()
        else:
            answer_ids, guess, closed = [t for t in new if t != enc.eot], None, False
        answer = tok.decode(answer_ids).strip()
        print(f"{BLUE}assistant>{END} {answer}")

        if guess is None and enc.eot not in new:
            print(f"{GREY}   (the answer hit the length limit, so it was cut off before the guess; try --max-answer 1200){END}")
        elif guess is None:
            print(f"{GREY}   (no hidden guess this time: the model ended its turn without opening <user_synthetic>){END}")
        else:
            note = "" if closed else "  (never closed the tag: cut off)"
            print(f"{GREEN}   hidden guess of your next message:{END} {guess!r}{note}")

        # 2) a few sampled alternatives from the same point (end of the answer), to see what else it considers
        if args.samples and guess is not None:
            prefix = ids + answer_ids + [enc.open]
            xs = torch.tensor([prefix], device=device)
            with torch.no_grad():
                outs = model.generate(xs, max_new_tokens=48, do_sample=True, temperature=1.0, top_p=0.95,
                                      num_return_sequences=args.samples, pad_token_id=enc.eot,
                                      eos_token_id=[enc.close, enc.eot])[:, len(prefix):].tolist()
            for k, o in enumerate(outs, 1):
                o = o[:o.index(enc.close)] if enc.close in o else [t for t in o if t != enc.eot]
                print(f"{GREY}   other possible guess {k}: {tok.decode(o).strip()!r}{END}")
        print()

        history.append({"role": "assistant", "content": answer})
        last_guess = guess


if __name__ == "__main__":
    main()

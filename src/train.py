"""Train the two tag rows (Minnow-style selective token training).

Everything is frozen except the <user_synthetic> / </user_synthetic> embedding rows (input and, on
untied models, output). Loss only on the span <user_synthetic> … </user_synthetic><|eot_id|>.

Efficiency choices (none changes what is learned):
- left padding, so every example's graded span sits at the end and the output layer is only computed
  for the last few positions (`logits_to_keep`), not for all ~1,000 context tokens x 128k vocab;
- examples grouped by similar length to waste little padding;
- trainable rows kept in fp32 (model.keep_rows_in_fp32), the frozen model in bf16.

Output (--out): rows.pt (the two trained rows = the whole trained "model"), log.jsonl, config.json.

Usage (Mac, small test):
    .venv/bin/python src/train.py --data data/processed/dev --out checkpoints/1b-test --max-train 2000
Usage (GPU):
    python src/train.py --data data/processed/dev --out checkpoints/1b-full
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import config
from examples import IGNORE, Encoder
from model import keep_rows_in_fp32, load, trained_rows


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_jsonl(path, limit=None, seed=0):
    rows = [json.loads(l) for l in open(path)]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def make_batches(encoded, batch_size, seed):
    """Shuffle, then sort within chunks of 50 batches by length so each batch has similar lengths."""
    idx = list(range(len(encoded)))
    random.Random(seed).shuffle(idx)
    chunk = batch_size * 50
    batches = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: len(encoded[i]["input_ids"]))
        batches += [part[k:k + batch_size] for k in range(0, len(part), batch_size)]
    random.Random(seed + 1).shuffle(batches)
    return batches


def collate(items, pad_id, device):
    """Left-pad: the graded span of every example ends at the last position."""
    L = max(len(x["input_ids"]) for x in items)
    ids, labels, mask = [], [], []
    for x in items:
        n = L - len(x["input_ids"])
        ids.append([pad_id] * n + x["input_ids"])
        labels.append([IGNORE] * n + x["labels"])
        mask.append([0] * n + [1] * len(x["input_ids"]))
    t = lambda v: torch.tensor(v, device=device)
    ids, labels, mask = t(ids), t(labels), t(mask)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    span = max(sum(1 for l in x["labels"] if l != IGNORE) for x in items)
    return ids, labels, mask, pos, span


def forward_loss(model, ids, labels, mask, pos, span, open_id, close_id):
    """Loss on the graded span, plus tag statistics for logging."""
    keep = span + 1  # positions L-keep .. L-1 predict tokens L-keep+1 .. L (the span lives in the last `span`)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=keep)
    logits = out.logits[:, :-1].float()               # predictions for the last `span` tokens
    tgt = labels[:, -span:]
    logp = torch.log_softmax(logits, -1)
    tok_lp = logp.gather(2, tgt.clamp(min=0)[..., None])[..., 0]
    valid = tgt != IGNORE
    loss = -(tok_lp * valid).sum() / valid.sum()
    with torch.no_grad():
        is_open, is_close = (tgt == open_id) & valid, (tgt == close_id) & valid
        reply = valid & ~is_open & ~is_close
        reply &= torch.roll(tgt, 1, 1) != close_id  # exclude the final <|eot_id|> (follows the close tag)
        stats = {
            "loss": loss.item(),
            "p_open": tok_lp[is_open].exp().mean().item(),
            "p_close": tok_lp[is_close].exp().mean().item(),
            "reply_nll": -(tok_lp[reply]).mean().item(),
        }
    return loss, stats


@torch.no_grad()
def evaluate(model, encoded, batch_size, pad_id, device, enc):
    model.eval()
    agg, n = {}, 0
    for b in make_batches(encoded, batch_size, seed=0):
        _, s = forward_loss(model, *collate([encoded[i] for i in b], pad_id, device), enc.open, enc.close)
        for k, v in s.items():
            agg[k] = agg.get(k, 0) + v * len(b)
        n += len(b)
    model.train()
    return {k: v / n for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODELS["dev"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=None, help="random subset of train examples")
    ap.add_argument("--max-val", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--eval-every", type=int, default=200, help="steps")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok, model = load(args.model, device=device, dtype=torch.bfloat16, init=True, trainable=True)
    keep_rows_in_fp32(model)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    enc = Encoder(tok)
    pad_id = enc.eot  # never attended to (mask 0) and never graded

    data = Path(args.data)
    train = [enc.encode(r) for r in read_jsonl(data / "train.jsonl", args.max_train, args.seed)]
    val = [enc.encode(r) for r in read_jsonl(data / "val.jsonl", args.max_val, args.seed)]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total = max(1, int(steps_per_epoch * args.epochs))
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    cfg = {**vars(args), "device": device, "train_examples": len(train), "val_examples": len(val),
           "steps": total, "trainable_params": sum(p.numel() for p in params)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2), flush=True)
    log = open(out / "log.jsonl", "w")

    def record(kind, step, stats):
        row = {"kind": kind, "step": step, "time": round(time.time() - t0, 1), **stats}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    t0 = time.time()
    record("val", 0, evaluate(model, val, args.batch_size, pad_id, device, enc))
    step, best, tokens = 0, float("inf"), 0
    epoch = 0
    while step < total:
        for b in make_batches(train, args.batch_size, args.seed + epoch):
            if step >= total:
                break
            batch = collate([train[i] for i in b], pad_id, device)
            tokens += int(batch[2].sum())
            loss, stats = forward_loss(model, *batch, enc.open, enc.close)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                record("train", step, {**stats, "lr": sched.get_last_lr()[0],
                                       "tokens_per_s": round(tokens / (time.time() - t0))})
            if step % args.eval_every == 0 or step == total:
                v = evaluate(model, val, args.batch_size, pad_id, device, enc)
                record("val", step, v)
                torch.save(trained_rows(model), out / "rows_last.pt")
                if v["loss"] < best:
                    best = v["loss"]
                    torch.save(trained_rows(model), out / "rows.pt")
        epoch += 1
    print(f"done: {step} steps, {time.time() - t0:.0f}s, best val loss {best:.4f}", flush=True)


if __name__ == "__main__":
    main()

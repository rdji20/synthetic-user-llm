#!/usr/bin/env bash
# Run ON the GPU machine, in the background so a dropped SSH connection doesn't stop it:
#   cd <project> && nohup bash scripts/remote/run_1b.sh > run_1b.log 2>&1 &
#   tail -f run_1b.log
# 1) smoke test (a few steps), 2) full 1B training, 3) E1 evaluation on the balanced test subset.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DATA=data/processed/dev

echo "== 1/3 smoke test"
$PY src/train.py --data $DATA --out checkpoints/1b-smoke --max-train 64 --max-val 32 \
    --batch-size 8 --eval-every 4 --grad-checkpointing

echo "== 2/3 full training"
$PY src/train.py --data $DATA --out checkpoints/1b-full --batch-size 8 --eval-every 200 --grad-checkpointing

echo "== 3/3 E1 evaluation"
$PY evaluation/baselines.py --data $DATA/test_balanced.jsonl --out results/e1_1b \
    --conditions E1 --rows checkpoints/1b-full/rows.pt --gen-per-category 20

echo "== done. On the Mac: scripts/remote/sync.sh down ..., then STOP/TERMINATE the machine."

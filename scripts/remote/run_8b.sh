#!/usr/bin/env bash
# Run ON the GPU machine, in the background so a dropped SSH connection doesn't stop it:
#   cd <project> && nohup bash scripts/remote/run_8b.sh > run_8b.log 2>&1 &
#   tail -f run_8b.log
# Same method and settings as the 1B run (run_1b.sh), on Llama 3 8B Instruct: only the two tags'
# input and output rows are trained (16,384 parameters; load() fails if the count differs).
# The 8B does not fit the Mac, so every 8B evaluation also runs here:
# 1) smoke test, 2) training, 3) baselines B0-B3, 4) E1 greedy + 5 samples with the B4 copy baseline,
# 5) kept vs dropped guesses.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DATA=data/processed/dev
MODEL=meta-llama/Meta-Llama-3-8B-Instruct
# the 8B weights (16 GB) go on the volume, not the small container disk; the HF token stays where hf auth login put it
if [ -d /workspace ]; then export HF_HUB_CACHE=/workspace/hf-cache; fi

echo "== 1/5 smoke test"
$PY src/train.py --model $MODEL --data $DATA --out checkpoints/8b-smoke --max-train 64 --max-val 32 \
    --batch-size 8 --eval-every 4 --grad-checkpointing

echo "== 2/5 full training"
$PY src/train.py --model $MODEL --data $DATA --out checkpoints/8b-full --batch-size 8 --eval-every 200 \
    --grad-checkpointing

echo "== 3/5 baselines B0-B3"
$PY evaluation/baselines.py --model $MODEL --data $DATA/test_balanced.jsonl --out results/baselines_8b \
    --conditions B0,B1,B2,B3 --gen-per-category 20

echo "== 4/5 E1 (greedy + 5 samples) and B4"
$PY evaluation/baselines.py --model $MODEL --data $DATA/test_balanced.jsonl --out results/e1_sampled_8b \
    --conditions E1,B4 --rows checkpoints/8b-full/rows.pt --gen-per-category 20 --samples 5

echo "== 5/5 kept guesses"
$PY evaluation/keep_guesses.py --model $MODEL --rows checkpoints/8b-full/rows.pt --n 50 \
    --out results/keep_guesses_8b

echo "== done. On the Mac: scripts/remote/sync.sh down ..., then STOP/TERMINATE the machine."

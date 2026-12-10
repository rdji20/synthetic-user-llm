# Training on a rented GPU (RunPod, or Lambda)

How to run training on a rented cloud GPU. First use: the full 1B run, which also tests the platform.
The scripts in `scripts/remote/` work on any Linux GPU machine reachable by SSH; RunPod is the default
(prepaid credit), Lambda works the same way.

## Cost

- **1B run:** ~1 hour of training on an A40 ($0.59/h).
- **8B run (2026-12-07):** `run_8b.sh` on an A40: 6.4 h training + ~45 min of evaluations ≈ 7.3 h ≈ $4.30.
  The pod also sat idle 8.8 h (~$5.20) waiting for the Hugging Face login: **have the Hugging Face login
  ready before creating the pod** (see Each run, step 4), and stop the pod if anything blocks the run.

Check current prices on the provider's site. **A machine costs money until it is stopped/terminated**, whether or not anything
runs. On RunPod, prepaid credit caps the damage: when it runs out, the pod stops.

## One-time setup (you)

1. **Account + credit.** RunPod: create an account at runpod.io and add prepaid credit (e.g. $10).
2. **SSH key** on the Mac, used only for rented GPUs (separate from the work key):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_gpu -C gpu
   ```
   Add the contents of `~/.ssh/id_ed25519_gpu.pub` in the provider's settings (RunPod: Settings → SSH Public Keys).
3. **Claude Code plugin (optional, done 2026-12-05):** the Runpod plugin (`runpod@runpod`) is installed. After
   `/reload-plugins` (or in a new session), sign in once via `/mcp` → **runpod** → **Sign in with Runpod**
   (OAuth, no API key stored). Claude can then create, list and stop pods.

## Each run

1. **Start a machine.**
   - RunPod: Deploy a GPU Pod → 1× A40 / L40S / A100 / RTX 4090 class GPU, template **Runpod PyTorch**,
     ~30 GB volume disk at `/workspace`, and enable **SSH over exposed TCP** (public IP). The pod's
     *Connect* panel shows `ssh root@<ip> -p <port>`.
   - **If every order is refused as "no instances available"** while the stock list shows the GPU in stock
     (2026-12-10: 7 refusals across A40, 4090, A5000, A100), drop the template and the volume disk: order the
     image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` directly, with SSH (22/tcp) and a 60 GB container
     disk and no `/workspace` volume. That order went through at once. Run `mkdir -p /workspace` on the pod
     before `sync.sh up`. `sync.sh` skips `checkpoints/` and `results/`, so copy needed rows and guesses with `scp`.
   - Lambda: 1× A10 or A100, your SSH key; user `ubuntu`, port 22.
2. **Copy the project up (Mac):**
   ```bash
   scripts/remote/sync.sh up root@<ip> <port>
   ```
   Code + `data/processed/dev` (~200 MB). RunPod → `/workspace/synthetic-user-llm`; Lambda (`ubuntu@<ip>`) → `~/synthetic-user-llm`.
3. **Install (on the machine):**
   ```bash
   ssh -i ~/.ssh/id_ed25519_gpu -p <port> root@<ip> 'bash /workspace/synthetic-user-llm/scripts/remote/setup.sh'
   ```
4. **Hugging Face login (you, on the machine):** Llama is gated, so the machine needs your token.
   ```bash
   ssh -i ~/.ssh/id_ed25519_gpu -p <port> root@<ip>
   /workspace/synthetic-user-llm/.venv/bin/hf auth login
   ```
   `hf auth login` opens a menu: **Log in with your browser** (default) prints a link to approve in your
   browser. To paste a token instead without the menu: `ssh -t ... bash /workspace/synthetic-user-llm/scripts/remote/hf_login.sh`.
5. **Train + evaluate (in the background, survives a dropped connection):**
   ```bash
   cd /workspace/synthetic-user-llm && nohup bash scripts/remote/run_1b.sh > run_1b.log 2>&1 &
   tail -f run_1b.log
   ```
   `run_1b.sh`: smoke test (8 steps) → full 1B training (`src/train.py`) → E1 evaluation on the balanced test
   subset (`evaluation/baselines.py --conditions E1`).
   8B: `run_8b.sh` (same pattern, log `run_8b.log`): smoke test → 8B training → baselines B0–B3 → E1 greedy + 5 samples
   with B4 → kept guesses. Every 8B evaluation runs on the GPU because the 8B does not fit the Mac.
6. **Bring results back (Mac):**
   ```bash
   scripts/remote/sync.sh down root@<ip> <port>
   ```
7. **Stop the machine (you):** RunPod → Stop, then Terminate the pod (a stopped pod still charges for its disk); Lambda → Terminate.

## What training writes

| File | Content |
|---|---|
| `checkpoints/<run>/rows.pt` | the two trained rows at the best validation loss: the whole trained model on top of the original Llama |
| `checkpoints/<run>/rows_last.pt` | the rows at the last evaluation |
| `checkpoints/<run>/log.jsonl` | every 20 steps: loss, P(opening tag), P(closing tag), reply NLL, speed; every 200 steps: the same on 500 validation examples |
| `checkpoints/<run>/config.json` | all settings, example counts, number of trainable parameters |

Training settings (defaults in `src/train.py`): 1 epoch, batch 8, AdamW lr 1e-3, no weight decay,
5% warmup then cosine decay, gradient clipping 1.0, frozen model in bf16 with the two rows in fp32,
gradient checkpointing on the GPU.

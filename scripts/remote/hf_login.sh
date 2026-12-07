#!/usr/bin/env bash
# Run ON the GPU machine (ssh -t ... bash scripts/remote/hf_login.sh): asks for a Hugging Face token
# (input hidden) and logs in, without hf's arrow-key menu. Llama is gated, so the machine needs it.
set -euo pipefail
cd "$(dirname "$0")/../.."
read -r -s -p "Paste your Hugging Face token and press Enter (it stays hidden): " t
echo
.venv/bin/hf auth login --token "$t" --no-add-to-git-credential >/dev/null
echo "Logged in as: $(.venv/bin/hf auth whoami 2>&1 | head -1)"

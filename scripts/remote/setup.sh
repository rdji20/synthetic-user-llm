#!/usr/bin/env bash
# Run ON the GPU machine, once, after sync.sh: installs uv + the pinned Python environment, checks the GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), "no CUDA GPU visible"
p = torch.cuda.get_device_properties(0)
print(f"GPU OK: {p.name}, {p.total_memory / 1e9:.0f} GB, torch {torch.__version__}")
PY
echo
echo "Next: log in to Hugging Face on this machine (needs your token; Llama is gated):"
echo "  $(pwd)/.venv/bin/hf auth login"

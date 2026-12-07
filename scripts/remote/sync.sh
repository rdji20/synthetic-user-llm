#!/usr/bin/env bash
# Run on the Mac. Copies code + the dev data to a rented GPU machine, or brings results back.
#   scripts/remote/sync.sh up   <user@host> [port]   # Mac -> GPU machine
#   scripts/remote/sync.sh down <user@host> [port]   # GPU machine -> Mac (checkpoints/ and results/)
# RunPod: user root, port = the pod's "SSH over exposed TCP" port; files go to /workspace.
# Lambda: user ubuntu, port 22; files go to the home folder.
set -euo pipefail
dir=$1; target=$2; port=${3:-22}
key=${GPU_KEY:-$HOME/.ssh/id_ed25519_gpu}
case $target in root@*) base=/workspace ;; *) base='~' ;; esac
ssh_cmd="ssh -i $key -p $port -o StrictHostKeyChecking=accept-new"
remote=$target:$base/synthetic-user-llm
cd "$(dirname "$0")/../.."
if [ "$dir" = up ]; then
  # minimal container images (RunPod) may not have rsync yet
  $ssh_cmd "$target" 'command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync)'
  rsync -az --no-owner --no-group --progress -e "$ssh_cmd" \
    --exclude .venv --exclude .git --exclude data/raw --exclude checkpoints --exclude results \
    --exclude '*.pyc' --exclude .DS_Store --exclude docs/chatgpt_planning_thread.txt \
    ./ "$remote/"
elif [ "$dir" = down ]; then
  rsync -az --no-owner --no-group --progress -e "$ssh_cmd" "$remote/checkpoints" "$remote/results" ./
else
  echo "usage: $0 up|down <user@host> [port]"; exit 1
fi

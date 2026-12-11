"""Assemble the Hugging Face release folders (release/build/<repo name>/) from the trained checkpoints.

Each folder holds: rows.safetensors (the trained rows, fp32), config.json, expectation.py (loader),
README.md (model card, from release/cards/), and Meta's LICENSE, USE_POLICY.md and NOTICE.

    .venv/bin/python release/build.py
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

RELEASES = {
    "Llama-3.2-1B-Expectation": {
        "base_model": "meta-llama/Llama-3.2-1B-Instruct", "checkpoint": "checkpoints/1b-full",
        "license_file": "LICENSE.txt",
        "notice": "Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. "
                  "All Rights Reserved.",
    },
    "Llama-3-8B-Expectation": {
        "base_model": "meta-llama/Meta-Llama-3-8B-Instruct", "checkpoint": "checkpoints/8b-full",
        "license_file": "LICENSE",
        "notice": "Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, "
                  "Inc. All Rights Reserved.",
    },
}


def build(name: str, spec: dict) -> Path:
    out = ROOT / "release/build" / name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / spec["checkpoint"]
    rows = torch.load(ckpt / "rows.pt", map_location="cpu")
    save_file({k: v.float().contiguous() for k, v in rows.items()}, out / "rows.safetensors")
    train_cfg = json.loads((ckpt / "config.json").read_text())
    cfg = {
        "base_model": spec["base_model"],
        "token_ids": [config.USER_SYN_OPEN_ID, config.USER_SYN_CLOSE_ID],
        "token_names": [config.USER_SYN_OPEN, config.USER_SYN_CLOSE],
        "replaces": "two of Llama 3's reserved special tokens (<|reserved_special_token_N|>)",
        "trained_tables": sorted(rows),
        "trained_parameters": sum(v.numel() for v in rows.values()),
        "format": "conversation in Llama 3 chat format without a system message, ending with the assistant's "
                  "answer left open; the model then writes <open> guess <close> <|eot_id|>",
        "training": train_cfg,
        "source": "https://github.com/rdji20/synthetic-user-llm",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    shutil.copy(ROOT / "release/expectation.py", out / "expectation.py")
    shutil.copy(hf_hub_download(spec["base_model"], spec["license_file"]), out / "LICENSE")
    shutil.copy(hf_hub_download(spec["base_model"], "USE_POLICY.md"), out / "USE_POLICY.md")
    (out / "NOTICE").write_text(spec["notice"] + "\n")
    card = ROOT / "release/cards" / f"{name}.md"
    if card.exists():
        shutil.copy(card, out / "README.md")
    return out


if __name__ == "__main__":
    for name, spec in RELEASES.items():
        out = build(name, spec)
        print(out.relative_to(ROOT), sorted(p.name for p in out.iterdir()))

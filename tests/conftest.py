import sys
from pathlib import Path

# Make `src/` importable as top-level modules (config, chat_format, model, ...).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

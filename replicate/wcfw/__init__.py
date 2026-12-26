"""Watercolor RL on Fireworks: the blog's task (renderer, prompts, splits) plugged into Fireworks' async GRPO recipe."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HALO = Path(os.environ.get("WCFW_HALO") or ROOT / "third_party/halo") / "competition/watercolor"
if not (HALO / "wetpaper.py").exists():
    raise SystemExit(f"{HALO} not found: run  bash replicate/setup.sh  first")
if str(HALO) not in sys.path:
    sys.path.insert(0, str(HALO))  # common, wcpaint, wetpaper: the blog's own task code, unchanged

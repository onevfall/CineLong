"""TIGER-DnR (JusperLee/TIGER, MIT License) cinematic dialogue / effects / music separator.

Adapted from look2hear/models/tiger_dnr.py and look2hear/layers/{activations,normalizations}.py
with relative imports and local safetensors loading via ``load_tiger_dnr()``.
"""

from __future__ import annotations

import json
from pathlib import Path

from .tiger_dnr import TIGERDNR


def load_tiger_dnr(model_dir: str | Path) -> TIGERDNR:
    from safetensors.torch import load_file

    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = TIGERDNR(**cfg)
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    return model.eval()

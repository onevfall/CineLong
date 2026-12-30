"""Portable path and weight resolution for CineLong evaluation.

All metric model weights resolve relative to a single environment variable
``CINELONG_EVAL_MODELS_DIR`` (with optional per-model environment overrides
``CINELONG_MODEL_<KEY>``). No cluster-specific or private paths are hardcoded.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"

AUDIO_SR = 16000
MANIFEST_FPS = 24.0

# Relative layout inside CINELONG_EVAL_MODELS_DIR. Users may mirror these
# subpaths or override any individual key via CINELONG_MODEL_<UPPER_KEY>.
MODEL_RELATIVE_PATHS: Dict[str, str] = {
    "whisper_large_v3": "pretrained_model/whisper-large-v3",
    "whisper_large_v3_turbo": "public_models/_eval_models/whisper-large-v3-turbo",
    "clip": "public_models/openai/clip-vit-large-patch14",
    "tiger_dnr": "public_models/JusperLee/TIGER-DnR",
    "campplus": "public_models/FunAudioLLM/CosyVoice2-0.5B/campplus.onnx",
    "syncnet": "pretrained_model/LatentSync-1.6/auxiliary/syncnet_v2.model",
    "s3fd": "pretrained_model/LatentSync-1.6/auxiliary/sfd_face.pth",
    "syncnet_src": "pretrained_model/evaluation_metrics/source/syncnet_python",
    "clap_630k": "pretrained_model/evaluation_metrics/weights/clap/630k-audioset-best.pt",
    "clap_src": "pretrained_model/evaluation_metrics/clap/src",
    "laion_clap": "public_models/laion/clap-htsat-unfused",
    "insightface_root": "public_models/_eval_models/insightface_bl",
    "vbench_cache": "public_models/_eval_models/vbench",
    "torch_home": "public_models/_eval_models/torch_hub",
}

# Fallback Hugging Face Hub IDs when a local mirror is absent and online mode is enabled.
HF_FALLBACK_IDS: Dict[str, str] = {
    "whisper_large_v3": "openai/whisper-large-v3",
    "whisper_large_v3_turbo": "openai/whisper-large-v3-turbo",
    "clip": "openai/clip-vit-large-patch14",
    "laion_clap": "laion/clap-htsat-unfused",
}


def models_root(override: Optional[str | Path] = None) -> Path:
    """Return the root directory holding downloaded evaluation weights."""
    if override is not None:
        return Path(override).expanduser()
    env_val = os.environ.get("CINELONG_EVAL_MODELS_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return REPO_ROOT / "models"


def resolve_model_path(
    key: str,
    models_dir: Optional[str | Path] = None,
    allow_hf_fallback: bool = False,
) -> Path | str:
    """Resolve a model weight path cleanly from env overrides or CINELONG_EVAL_MODELS_DIR.

    Resolution priority:
      1. Per-model env var ``CINELONG_MODEL_<UPPER_KEY>``
      2. ``<models_root>/<MODEL_RELATIVE_PATHS[key]>``
      3. Direct flat layout ``<models_root>/<basename>`` if it exists
      4. Hugging Face Hub model ID (only when ``allow_hf_fallback=True``)
    """
    if key not in MODEL_RELATIVE_PATHS:
        raise KeyError(f"Unknown model key {key!r}; valid keys: {sorted(MODEL_RELATIVE_PATHS)}")

    env_key = f"CINELONG_MODEL_{key.upper()}"
    direct_env = os.environ.get(env_key, "").strip()
    if direct_env:
        return Path(direct_env).expanduser()

    root = models_root(models_dir)
    rel = MODEL_RELATIVE_PATHS[key]
    primary = root / rel
    if primary.exists():
        return primary

    # Also support flat layout under CINELONG_EVAL_MODELS_DIR/<leaf_name>.
    leaf = Path(rel).name
    flat = root / leaf
    if flat.exists():
        return flat

    # Check common alternative relative path for whisper-large-v3-turbo.
    if key == "whisper_large_v3_turbo":
        alt = root / "pretrained_model" / "whisper-large-v3-turbo"
        if alt.exists():
            return alt

    if allow_hf_fallback and key in HF_FALLBACK_IDS:
        return HF_FALLBACK_IDS[key]
    return primary


def all_model_paths(models_dir: Optional[str | Path] = None) -> Dict[str, Path]:
    """Return a dict mapping every known model key to its resolved Path."""
    return {k: Path(resolve_model_path(k, models_dir=models_dir, allow_hf_fallback=False))
            for k in MODEL_RELATIVE_PATHS}


def ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"


def ffprobe_bin() -> str:
    return os.environ.get("FFPROBE_BIN") or shutil.which("ffprobe") or "ffprobe"


def scratch_dir(override: Optional[str | Path] = None) -> Path:
    if override is not None:
        base = Path(override).expanduser()
    else:
        env_val = os.environ.get("CINELONG_EVAL_SCRATCH", "").strip()
        if env_val:
            base = Path(env_val).expanduser()
        else:
            base = Path(tempfile.gettempdir()) / "cinelong_eval_scratch"
    base.mkdir(parents=True, exist_ok=True)
    return base


def benchmark_dir(benchmark: str, override: Optional[str | Path] = None) -> Path:
    """Resolve benchmark root for ``bench30`` or ``longer15``."""
    if override is not None:
        return Path(override).expanduser()
    aliases = {
        "bench30": "cinelong_bench_30",
        "cinelong_bench_30": "cinelong_bench_30",
        "longer15": "cinelong_longer_15",
        "cinelong_longer_15": "cinelong_longer_15",
    }
    if benchmark not in aliases:
        raise ValueError(f"Unknown benchmark {benchmark!r}; expected 'bench30' or 'longer15'")
    return BENCHMARKS_ROOT / aliases[benchmark]

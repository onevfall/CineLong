#!/usr/bin/env python
"""Multi-chunk CineLong autoregressive audio-video rollout CLI on MiniMax-H3 FL2VA.

Paper-aligned defaults:
- Memory capacity: ``--max-memory-chunks 2``
- Short-term boundary tail: ``--tail-clips 1`` (22 pixel frames -> 7 latent frames,
  37 aligned stereo audio latent frames)
- Keyframe cap per chunk: ``--max-keyframes-per-chunk 12``
- Canvas: ``480x832``, ``24`` fps, ``50`` denoising steps, ``flow_shift=12.0``,
  ``audio_flow_shift=3.0``, ``cfg_scale=1.0``
- Opening chunk backbone: ``--empty-memory-backbone base`` (native unadapted
  MiniMax-H3 FL2VA for Chunk 0; CineLong LoRA for Chunks >= 1)
- Memory selection: ``router`` (GDMA), ``recent``, ``random``, or ``none``, plus
  deterministic offline ``--replay-routing-dir`` support.

Writes each case directly to ``<output_dir>/<case_id>/`` following the canonical
rollout layout (``chunk_XX.mp4``, ``rollout.mp4``, ``rollout.json``, ``routing/``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field

import torch
from PIL import Image

# Support both `python -m cinelong.rollout` and direct script execution.
if __package__ in (None, ""):
    _THIS_DIR = pathlib.Path(__file__).resolve().parent
    _PARENT_DIR = _THIS_DIR.parent
    for _p in (str(_PARENT_DIR), str(_THIS_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from cinelong.chunk0_cache import Chunk0Cache, build_key as chunk0_cache_key
    from cinelong.gdma_router import (
        BACKENDS as ROUTER_BACKENDS,
        DEFAULT_API_KEY_ENV,
        DEFAULT_MAX_RETRIES,
        DEFAULT_PARALLEL,
        DEFAULT_ROUTER_MODEL,
        DEFAULT_TIMEOUT_SEC,
        MAX_EVIDENCE_IMAGES,
        CandidateRef,
        GDMARoutingAgent,
        HistoryChunkCard,
        HistoryRoutingRequest,
        StoryBeat,
        TargetBrief,
        image_evidence,
        load_persisted_route,
        load_replay_route,
        make_backend,
    )
    from cinelong.keyframe_candidates import (
        DEFAULT_CHUNK_BUDGET_SEC,
        DEFAULT_CLIP_MODEL_ID,
        DEFAULT_CLIP_THRESHOLD,
        DEFAULT_CLIP_THRESHOLD_STEP,
        DEFAULT_FRAME_STRIDE,
        DEFAULT_HPS_DROP_MARGIN,
        DEFAULT_JPEG_QUALITY,
        DEFAULT_MAX_PER_CHUNK,
        DEFAULT_MAX_PER_SHOT,
        DEFAULT_SHOT_BUDGET_SEC,
        ClipEmbedder,
        HPSv3Client,
        build_chunk_candidates,
        write_candidates,
    )
    from cinelong.shot_detect import (
        DEFAULT_MIN_SCENE_LEN,
        DEFAULT_THRESHOLD,
        ShotSpan,
        detect_shot_spans,
        thin_shots,
        uniform_pick,
    )
else:
    from .chunk0_cache import Chunk0Cache, build_key as chunk0_cache_key
    from .gdma_router import (
        BACKENDS as ROUTER_BACKENDS,
        DEFAULT_API_KEY_ENV,
        DEFAULT_MAX_RETRIES,
        DEFAULT_PARALLEL,
        DEFAULT_ROUTER_MODEL,
        DEFAULT_TIMEOUT_SEC,
        MAX_EVIDENCE_IMAGES,
        CandidateRef,
        GDMARoutingAgent,
        HistoryChunkCard,
        HistoryRoutingRequest,
        StoryBeat,
        TargetBrief,
        image_evidence,
        load_persisted_route,
        load_replay_route,
        make_backend,
    )
    from .keyframe_candidates import (
        DEFAULT_CHUNK_BUDGET_SEC,
        DEFAULT_CLIP_MODEL_ID,
        DEFAULT_CLIP_THRESHOLD,
        DEFAULT_CLIP_THRESHOLD_STEP,
        DEFAULT_FRAME_STRIDE,
        DEFAULT_HPS_DROP_MARGIN,
        DEFAULT_JPEG_QUALITY,
        DEFAULT_MAX_PER_CHUNK,
        DEFAULT_MAX_PER_SHOT,
        DEFAULT_SHOT_BUDGET_SEC,
        ClipEmbedder,
        HPSv3Client,
        build_chunk_candidates,
        write_candidates,
    )
    from .shot_detect import (
        DEFAULT_MIN_SCENE_LEN,
        DEFAULT_THRESHOLD,
        ShotSpan,
        detect_shot_spans,
        thin_shots,
        uniform_pick,
    )

from diffsynth.core import ModelConfig
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline
from diffsynth.pipelines.minimax_h3_keyframe_memory import (
    FRAME_UNITS,
    PAST,
    VAE_CLIP_FRAMES,
    VAE_CLIP_LATENTS,
    ChunkMemory,
    KeyframeMemoryConfig,
    MemoryContext,
)
from diffsynth.utils.data.audio import convert_to_stereo, resample_waveform
from diffsynth.utils.data.audio_video import write_video_audio

FRAME_RATE = 24
TIME_DIVISION_FACTOR = VAE_CLIP_FRAMES  # 17
TIME_DIVISION_REMAINDER = 5
AUDIO_SAMPLE_RATE = 32000
DEFAULT_CHUNK_FRAMES = 345

CONTINUE_TAG_MODES = ("keep", "force-discontinuous", "strip")
DISCONTINUOUS_CONTINUE_TEXT = (
    "The first shot of current video and the last shot of previous video are discontinuous."
)
CONTINUE_PATTERN = re.compile(r"<Continue>.*?</Continue>\s*", re.DOTALL)

MEMORY_SELECTIONS = ("router", "recent", "random", "none")
EMPTY_MEMORY_BACKBONES = ("base", "lora")
KEYFRAME_PICKS = ("auto", "shot_agent", "shot_top_quality", "shot_mid", "time_mid")
KEYFRAME_CANDIDATE_MODES = ("auto", "none", "storymem")


# -- geometry & audio/video helpers --------------------------------------------


def snap_frames(num_frames: int) -> int:
    """Round up to the nearest ``17n + 5`` MiniMax-H3 video VAE grid length."""
    num_frames = max(int(num_frames), TIME_DIVISION_REMAINDER)
    if num_frames % TIME_DIVISION_FACTOR == TIME_DIVISION_REMAINDER:
        return num_frames
    steps = (
        num_frames - TIME_DIVISION_REMAINDER + TIME_DIVISION_FACTOR - 1
    ) // TIME_DIVISION_FACTOR
    return steps * TIME_DIVISION_FACTOR + TIME_DIVISION_REMAINDER


def tail_pixel_frames(clips: int) -> int:
    """Pixel frames covered by ``clips`` boundary tail clips: ``17k + 5``."""
    return TIME_DIVISION_FACTOR * int(clips) + TIME_DIVISION_REMAINDER if clips else 0


def tail_latent_frames(clips: int) -> int:
    """Latent frames covered by ``clips`` boundary tail clips: ``5k + 2``."""
    return VAE_CLIP_LATENTS * int(clips) + 2 if clips else 0


def apply_continue_tag(prompt: str, mode: str) -> str:
    if mode == "keep" or "<Continue>" not in prompt:
        return prompt
    if mode == "strip":
        return CONTINUE_PATTERN.sub("", prompt, count=1)
    if mode == "force-discontinuous":
        return CONTINUE_PATTERN.sub(
            f"<Continue>{DISCONTINUOUS_CONTINUE_TEXT}</Continue>\n", prompt, count=1
        )
    raise ValueError(f"unknown --continue-tag {mode!r}")


def fit_audio(
    waveform: torch.Tensor,
    frames: int,
    fps: int,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> torch.Tensor:
    """Trim or zero-pad stereo audio waveform to exact video frame duration."""
    want = int(round(frames / fps * sample_rate))
    waveform = convert_to_stereo(waveform.float().cpu())
    if waveform.shape[-1] > want:
        return waveform[..., :want]
    if waveform.shape[-1] < want:
        pad = torch.zeros(
            waveform.shape[:-1] + (want - waveform.shape[-1],),
            dtype=waveform.dtype,
        )
        return torch.cat([waveform, pad], dim=-1)
    return waveform


def check_av_lengths(
    video: list[Image.Image],
    audio: torch.Tensor | None,
    name: str,
    *,
    fps: int,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> None:
    """Refuse writing an MP4 whose audio and video lengths drift by more than 1 frame."""
    if audio is None:
        return
    video_seconds = len(video) / fps
    audio_seconds = audio.shape[-1] / sample_rate
    if abs(audio_seconds - video_seconds) > 1.0 / fps:
        raise RuntimeError(
            f"{name}: audio is {audio_seconds:.3f}s but video is {video_seconds:.3f}s "
            f"({len(video)} frames @ {fps}fps)"
        )


def write_checked(
    video: list[Image.Image],
    audio: torch.Tensor | None,
    path,
    *,
    fps: int,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> None:
    fitted = fit_audio(audio, len(video), fps, sample_rate=sample_rate) if audio is not None else None
    check_av_lengths(video, fitted, pathlib.Path(path).name, fps=fps, sample_rate=sample_rate)
    write_video_audio(video, fitted, str(path), fps=fps, audio_sample_rate=sample_rate)


# -- text embedding cache helper -----------------------------------------------


def text_embedding_path(prompt: str, root: str | pathlib.Path, layout: str = "t2va") -> pathlib.Path:
    digest = hashlib.sha256()
    digest.update(layout.encode("utf-8"))
    digest.update(b"\0")
    digest.update(prompt.encode("utf-8"))
    key = digest.hexdigest()
    return pathlib.Path(root) / "text_emb" / layout / key[:2] / f"{key}.pt"


def load_cached_text_embedding(prompt: str, root: str | pathlib.Path, name: str) -> dict[str, torch.Tensor]:
    path = text_embedding_path(prompt, root, layout="t2va")
    if not path.is_file():
        raise FileNotFoundError(
            f"{name}: no cached t2va text embedding at {path}. "
            f"Omit --text-embed-root to encode prompts online with the text encoder."
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    embeds = payload["prompt_embeds"]
    tags = payload["text_token_tags"]
    if payload.get("layout") not in (None, "t2va"):
        raise ValueError(f"{name}: cached embedding layout is {payload.get('layout')!r}, expected 't2va'")
    if embeds.shape[0] != tags.shape[0]:
        raise ValueError(
            f"{name}: cached embedding has {embeds.shape[0]} rows vs {tags.shape[0]} token tags"
        )
    return {"emb": embeds, "tags": tags}


def text_embed_digest(text_embed: dict[str, torch.Tensor] | None) -> str | None:
    """Compute a deterministic SHA-256 digest over precomputed ``(emb, tags)`` tensors."""
    if text_embed is None:
        return None
    digest = hashlib.sha256()
    for key in ("emb", "tags"):
        tensor = text_embed[key].detach().cpu().contiguous()
        digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}:".encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def release_case_slots(slots: list["Slot"]) -> None:
    """Free decoded RGB frames, waveforms, and cached latents once a case finishes."""
    for slot in slots:
        slot.video.clear()
        slot.audio = None
        slot.audio_latent = None
        slot.tail_latent = None
        slot.keyframes.clear()
        slot.encoded.clear()
        slot.text_embed = None
        slot.candidates = None


# -- case / slot structures ----------------------------------------------------


@dataclass
class Slot:
    """One chunk window on a case's output timeline."""

    index: int
    chunk_index: int
    start_frame: int
    frames: int
    caption: str
    state: str = "empty"
    shots: list[ShotSpan] = field(default_factory=list)
    candidates: object | None = None
    keyframes: list[tuple[torch.Tensor, int]] = field(default_factory=list)
    encoded: dict[int, torch.Tensor] = field(default_factory=dict)
    audio_latent: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    video: list[Image.Image] = field(default_factory=list)
    tail_latent: torch.Tensor | None = None
    text_embed: dict[str, torch.Tensor] | None = None
    slot_record: dict | None = None

    @property
    def ready(self) -> bool:
        return self.state != "empty"


def read_cases_csv(csv_path: pathlib.Path) -> "OrderedDict[str, list[dict]]":
    csv.field_size_limit(sys.maxsize)
    cases: OrderedDict[str, list[dict]] = OrderedDict()
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path}: CSV has no header")
        id_col = "eval_case_id" if "eval_case_id" in reader.fieldnames else "case_id"
        if id_col not in reader.fieldnames:
            raise ValueError(
                f"{csv_path}: expected 'eval_case_id' or 'case_id' column, got {reader.fieldnames}"
            )
        for row in reader:
            cases.setdefault(row[id_col], []).append(row)
    for case_id, rows in cases.items():
        if all("chunk_index" in r and r["chunk_index"] != "" for r in rows):
            rows.sort(key=lambda r: int(r["chunk_index"]))
            if [int(r["chunk_index"]) for r in rows] != list(range(len(rows))):
                raise ValueError(f"{case_id}: chunk_index is not 0..{len(rows) - 1}")
        else:
            for idx, r in enumerate(rows):
                r["chunk_index"] = str(idx)
    return cases


def read_cases_from_prompts(prompts: list[str], *, case_id: str = "case_001", frames: int = DEFAULT_CHUNK_FRAMES) -> "OrderedDict[str, list[dict]]":
    rows = [
        {
            "eval_case_id": case_id,
            "chunk_index": str(idx),
            "frames": str(frames),
            "prompt": prompt,
        }
        for idx, prompt in enumerate(prompts)
    ]
    return OrderedDict([(case_id, rows)])


def select_case_ids(cases: "OrderedDict[str, list[dict]]", args) -> list[str]:
    ids = list(cases.keys())
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        missing = [c for c in wanted if c not in cases]
        if missing:
            raise ValueError(f"unknown case IDs: {missing}")
        ids = wanted
    elif args.limit and args.limit > 0:
        ids = ids[: args.limit]
    return ids[args.shard_index :: args.num_shards]


def build_slots(rows: list[dict], *, continue_tag: str, default_frames: int = DEFAULT_CHUNK_FRAMES) -> list[Slot]:
    slots: list[Slot] = []
    cursor = 0
    for idx, row in enumerate(rows):
        if row.get("source_start_frame") not in (None, "") and row.get("source_end_frame") not in (None, ""):
            raw_frames = int(row["source_end_frame"]) - int(row["source_start_frame"])
        elif row.get("frames") not in (None, ""):
            raw_frames = int(row["frames"])
        else:
            raw_frames = int(default_frames)
        frames = snap_frames(raw_frames)
        caption = apply_continue_tag(row["prompt"], continue_tag)
        slots.append(
            Slot(
                index=idx,
                chunk_index=int(row.get("chunk_index", idx)),
                start_frame=cursor,
                frames=frames,
                caption=caption,
            )
        )
        cursor += frames
    return slots


# -- pipeline loading & LoRA verification --------------------------------------


def resolve_fl2va_dir(base_model_dir: pathlib.Path) -> pathlib.Path:
    if (base_model_dir / "FL2VA" / "transformer").is_dir():
        return base_model_dir / "FL2VA"
    return base_model_dir


def collect_base_model_paths(args) -> tuple[list[str], str | None]:
    """Return explicit ``(base_model_paths, processor_path)`` for chunk0 cache keying."""
    if args.base_model_dir is not None:
        fl2va = resolve_fl2va_dir(pathlib.Path(args.base_model_dir))
        paths = sorted(str(p) for p in (fl2va / "transformer").glob("model*.safetensors"))
        paths.append(str(fl2va / "video_vae" / "source" / "model.safetensors"))
        paths.append(str(fl2va / "audio_vae" / "model.safetensors"))
        if args.text_embed_root is None:
            paths.extend(sorted(str(p) for p in (fl2va / "text_encoder").glob("model*.safetensors")))
        proc = fl2va / "processor"
        return paths, (str(proc) if proc.is_dir() else None)
    return [f"{args.base_model_id}:FL2VA"], f"{args.base_model_id}:FL2VA/processor"


def resolve_vram_limit(args, device: str) -> float | None:
    """Resolve DiffSynth VRAM budget in GiB when CPU offloading is enabled."""
    use_offload = bool(getattr(args, "low_vram", False) or getattr(args, "vram_limit", None) is not None)
    if not use_offload:
        return None
    explicit = getattr(args, "vram_limit", None)
    if explicit is not None:
        if explicit <= 0:
            raise ValueError(f"--vram-limit must be > 0, got {explicit}")
        return float(explicit)
    total_gb = torch.cuda.mem_get_info(device)[1] / (1024 ** 3)
    # Leave 6 GiB headroom for 345-frame (~49k-token) DiT activations on 80 GB GPUs.
    return max(16.0, total_gb - 6.0)


def load_pipeline(args) -> MiniMaxH3Pipeline:
    """Load MiniMax-H3 FL2VA natively via ``MiniMaxH3Pipeline.from_pretrained``."""
    device = args.device
    vram_limit = resolve_vram_limit(args, device)
    if vram_limit is not None:
        vram_config = {
            "offload_dtype": torch.bfloat16,
            "offload_device": "cpu",
            "onload_dtype": torch.bfloat16,
            "onload_device": "cpu",
            "preparing_dtype": torch.bfloat16,
            "preparing_device": device,
            "computation_dtype": torch.bfloat16,
            "computation_device": device,
        }
    else:
        vram_config = {}

    need_text_encoder = args.text_embed_root is None
    model_configs: list[ModelConfig] = []

    if args.base_model_dir is not None:
        fl2va = resolve_fl2va_dir(pathlib.Path(args.base_model_dir))
        if need_text_encoder:
            te_shards = sorted(str(p) for p in (fl2va / "text_encoder").glob("model*.safetensors"))
            if not te_shards:
                raise FileNotFoundError(f"no text_encoder safetensors found under {fl2va / 'text_encoder'}")
            model_configs.append(ModelConfig(path=te_shards, **vram_config))
        dit_shards = sorted(str(p) for p in (fl2va / "transformer").glob("model*.safetensors"))
        if not dit_shards:
            raise FileNotFoundError(f"no transformer safetensors found under {fl2va / 'transformer'}")
        model_configs.append(ModelConfig(path=dit_shards, **vram_config))
        model_configs.append(
            ModelConfig(path=str(fl2va / "video_vae" / "source" / "model.safetensors"), **vram_config)
        )
        model_configs.append(
            ModelConfig(path=str(fl2va / "audio_vae" / "model.safetensors"), **vram_config)
        )
        proc_dir = fl2va / "processor"
        processor_config = ModelConfig(path=str(proc_dir)) if proc_dir.is_dir() else None
    else:
        if need_text_encoder:
            model_configs.append(
                ModelConfig(
                    model_id=args.base_model_id,
                    origin_file_pattern="FL2VA/text_encoder/model*.safetensors",
                    **vram_config,
                )
            )
        model_configs.append(
            ModelConfig(
                model_id=args.base_model_id,
                origin_file_pattern="FL2VA/transformer/model*.safetensors",
                **vram_config,
            )
        )
        model_configs.append(
            ModelConfig(
                model_id=args.base_model_id,
                origin_file_pattern="FL2VA/video_vae/source/model.safetensors",
                **vram_config,
            )
        )
        model_configs.append(
            ModelConfig(
                model_id=args.base_model_id,
                origin_file_pattern="FL2VA/audio_vae/model.safetensors",
                **vram_config,
            )
        )
        processor_config = (
            ModelConfig(model_id=args.base_model_id, origin_file_pattern="FL2VA/processor/")
            if need_text_encoder
            else None
        )

    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=model_configs,
        processor_config=processor_config,
        vram_limit=vram_limit,
    )
    # Keep DiT LoRA application unfused (activation-space residual via DiffSynth's native
    # LoRAHotLoadMixin) in both full-VRAM and --low-vram modes: small-norm rank-128 LoRA
    # deltas (||B@A|| ~ 1e-3 * ||W||) suffer severe BF16 quantization underflow if fused
    # directly into BF16 base weights, whereas unfused hot-loading is bit-exact and allows
    # zero-copy base/LoRA switching via pipe.clear_lora() / pipe.load_lora().
    if not getattr(pipe.dit, "vram_management_enabled", False):
        pipe.dit = pipe.enable_lora_hot_loading(pipe.dit)
    return pipe


def load_lora_checked(
    pipe: MiniMaxH3Pipeline,
    lora_path: str | pathlib.Path,
    *,
    alpha: float = 1.0,
    expected_modules: int | None = None,
) -> int:
    """Load CineLong LoRA via native ``pipe.load_lora`` and assert non-zero patched layers."""
    from safetensors.torch import load_file

    path = pathlib.Path(lora_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA checkpoint not found: {path}")

    raw_sd = load_file(str(path), device="cpu")
    loader = pipe.lora_loader(device="cpu", torch_dtype=pipe.torch_dtype)
    converted = loader.convert_state_dict(raw_sd)
    lora_modules = {
        k[: -len(".lora_B.weight")]
        for k in converted
        if k.endswith(".lora_B.weight") and f"{k[: -len('.lora_B.weight')]}.lora_A.weight" in converted
    }
    if not lora_modules:
        raise RuntimeError(f"{path}: LoRA checkpoint produced 0 valid (lora_A, lora_B) module pairs")

    nonzero_b = sum(
        1
        for mod in lora_modules
        if converted[f"{mod}.lora_B.weight"].detach().float().abs().sum().item() > 0.0
    )
    if nonzero_b == 0:
        raise RuntimeError(f"{path}: all {len(lora_modules)} lora_B tensors are zero")

    dit_modules = {name for name, _ in pipe.dit.named_modules()}
    matched = len(lora_modules & dit_modules)
    if matched <= 0 or matched != len(lora_modules):
        missing = sorted(lora_modules - dit_modules)[:5]
        raise RuntimeError(
            f"{path}: matched only {matched}/{len(lora_modules)} DiT modules (missing examples: {missing})"
        )
    if expected_modules is not None and matched != expected_modules:
        raise RuntimeError(
            f"{path}: expected {expected_modules} DiT LoRA modules, matched {matched}"
        )

    if not getattr(pipe.dit, "vram_management_enabled", False) and hasattr(pipe, "enable_lora_hot_loading"):
        pipe.dit = pipe.enable_lora_hot_loading(pipe.dit)

    use_hotload = bool(getattr(pipe.dit, "vram_management_enabled", False))
    pipe.load_lora(pipe.dit, str(path), alpha=alpha, hotload=use_hotload)

    if getattr(pipe.dit, "vram_management_enabled", False):
        patched = sum(
            1
            for _, module in pipe.dit.named_modules()
            if hasattr(module, "lora_A_weights") and len(module.lora_A_weights) > 0
        )
        if patched != matched:
            raise RuntimeError(
                f"{path}: hotload patched {patched} modules, expected {matched}"
            )
        updated_num = patched
    else:
        updated_num = matched

    print(
        f"[cinelong] loaded LoRA {path.name}: {updated_num} modules patched "
        f"({nonzero_b}/{len(lora_modules)} non-zero lora_B)",
        flush=True,
    )
    return updated_num


# -- VAE encoding helpers ------------------------------------------------------


@torch.no_grad()
def encode_keyframe(pipe: MiniMaxH3Pipeline, image: Image.Image, height: int, width: int) -> torch.Tensor:
    pipe.load_models_to_device(["video_vae"])
    resized = image.convert("RGB").resize((width, height), Image.LANCZOS)
    tensor = pipe.preprocess_image(resized, torch_dtype=torch.float32, min_value=0)
    latent = pipe.video_vae.encode_video(tensor, dtype=pipe.torch_dtype, process_image=True)
    return latent.detach().cpu()


@torch.no_grad()
def encode_tail_latent(
    pipe: MiniMaxH3Pipeline,
    frames: list[Image.Image],
    canvas: tuple[int, int],
    clips: int,
) -> torch.Tensor:
    height, width = canvas
    wanted = tail_pixel_frames(clips)
    if len(frames) < wanted:
        raise RuntimeError(
            f"boundary tail requires {wanted} pixel frames but slot produced {len(frames)}"
        )
    pipe.load_models_to_device(["video_vae"])
    tail = [f.convert("RGB").resize((width, height), Image.LANCZOS) for f in frames[-wanted:]]
    tensor = pipe.preprocess_video(tail, torch_dtype=torch.float32, min_value=0)
    latent = pipe.video_vae.encode_video(tensor, dtype=pipe.torch_dtype, process_image=False)
    expected_t = tail_latent_frames(clips)
    if int(latent.shape[2]) != expected_t:
        raise RuntimeError(
            f"boundary tail encoded to {int(latent.shape[2])} latent frames, expected {expected_t}"
        )
    return latent.detach().cpu()


@torch.no_grad()
def encode_waveform(pipe: MiniMaxH3Pipeline, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    pipe.load_models_to_device(["audio_vae"])
    wav = resample_waveform(
        convert_to_stereo(waveform).float(), sample_rate, pipe.audio_vae.sample_rate
    )
    wav = wav[:2].to(device=pipe.device, dtype=pipe.torch_dtype)
    return pipe.audio_vae.encode_audio(wav, dtype=pipe.torch_dtype).detach().cpu()


def encode_offsets(
    pipe: MiniMaxH3Pipeline,
    frames: list[Image.Image],
    canvas: tuple[int, int],
    offsets: list[int],
    *,
    cache: dict[int, torch.Tensor],
    save_to: pathlib.Path | None = None,
    tag: str = "",
) -> list[tuple[torch.Tensor, int]]:
    height, width = canvas
    for offset in offsets:
        if offset not in cache:
            cache[offset] = encode_keyframe(pipe, frames[offset], height, width)
            if save_to is not None:
                save_to.mkdir(parents=True, exist_ok=True)
                frames[offset].save(save_to / f"{tag}_f{offset:04d}.png")
    return [(cache[offset], offset) for offset in offsets]


# -- memory selection & boundary tail assembly ---------------------------------


def _deterministic_random_subset(seed_material: str, population: list[int], size: int) -> list[int]:
    scored = []
    for index in population:
        digest = hashlib.blake2b(f"{seed_material}|{index}".encode("utf-8"), digest_size=8).digest()
        unit = int.from_bytes(digest, "big") / float(1 << 64)
        scored.append((unit, index))
    scored.sort()
    return sorted(index for _, index in scored[:size])


def select_past_indices(
    candidates: list[Slot],
    target: Slot,
    *,
    mode: str,
    capacity: int,
    case_id: str,
    selection_seed: int,
    route=None,
) -> list[int]:
    available = [slot.index for slot in candidates]
    if not available or mode == "none" or capacity <= 0:
        return []
    if route is not None:
        selected = list(route.selected_chunk_ids)
    elif len(available) <= capacity:
        selected = available
    elif mode == "recent":
        selected = available[-capacity:]
    elif mode == "random":
        selected = _deterministic_random_subset(
            f"memsel|{selection_seed}||{case_id}|{target.index}",
            available,
            capacity,
        )
    elif mode == "router":
        raise RuntimeError(f"slot {target.index}: --memory-selection router requires a route")
    else:
        raise ValueError(f"unknown --memory-selection {mode!r}")

    # Validate strict invariants.
    if len(selected) != len(set(selected)):
        raise RuntimeError(f"slot {target.index}: duplicate selected chunks {selected}")
    if len(selected) > capacity:
        raise RuntimeError(f"slot {target.index}: selected {len(selected)} > capacity {capacity}")
    avail_set = set(available)
    if any(i not in avail_set or i >= target.index for i in selected):
        raise RuntimeError(f"slot {target.index}: illegal chunk ids {selected}")
    return sorted(selected)


def boundary_tail_for(slots: list[Slot], target: Slot, clips: int):
    """Assemble STM ``(tail, tail_audio, tail_record, audio_head)`` from predecessor."""
    if not clips or target.index == 0:
        return None, None, None, None
    predecessor = slots[target.index - 1]
    emitted = len(predecessor.video)
    if not predecessor.ready or predecessor.tail_latent is None:
        raise RuntimeError(
            f"slot {target.index}: --tail-clips {clips} requires filled predecessor slot {target.index - 1}"
        )
    if predecessor.start_frame + emitted != target.start_frame:
        raise RuntimeError(
            f"slot {target.index}: predecessor ends at {predecessor.start_frame + emitted} "
            f"but target starts at {target.start_frame}"
        )
    tail_px = tail_pixel_frames(clips)
    rel_pred_start = predecessor.start_frame - target.start_frame
    tail = (predecessor.tail_latent, rel_pred_start + emitted - tail_px)
    record = {
        "slot": predecessor.index,
        "rel_start_frame": tail[1],
        "latent_t": int(predecessor.tail_latent.shape[2]),
        "pixel_frames": tail_px,
        "audio_head": None,
        "audio_tail": None,
    }
    tail_audio = None
    head = None
    if predecessor.audio_latent is not None:
        head = round((emitted - tail_px) * FRAME_UNITS)
        audio_t = int(predecessor.audio_latent.shape[-1])
        if not 0 < head < audio_t:
            raise RuntimeError(
                f"slot {target.index}: audio split head={head} invalid for audio_t={audio_t}"
            )
        tail_audio = (
            predecessor.audio_latent[..., head:],
            rel_pred_start * FRAME_UNITS + head,
        )
        record["audio_head"] = head
        record["audio_tail"] = audio_t - head
    return tail, tail_audio, record, head


def assemble_memory_context(
    slots: list[Slot],
    target: Slot,
    *,
    args,
    case_id: str,
    route,
    encode_chosen,
    pick_mode: str = "auto",
) -> tuple[MemoryContext, dict]:
    """Assemble LTM ``ChunkMemory`` list (with predecessor audio prefix split) + STM tail."""
    candidates = [s for s in slots if s.ready and s.index < target.index]
    selected = select_past_indices(
        candidates,
        target,
        mode=args.memory_selection,
        capacity=args.max_memory_chunks,
        case_id=case_id,
        selection_seed=args.memory_selection_seed,
        route=route,
    )
    tail, tail_audio, tail_record, tail_head = boundary_tail_for(slots, target, args.tail_clips)

    past_chunks: list[ChunkMemory] = []
    past_records: list[dict] = []
    use_router_keyframes = pick_mode in ("auto", "shot_agent")
    for idx in selected:
        slot = slots[idx]
        if use_router_keyframes and route is not None and idx in route.keyframes:
            offsets = [frame for _, frame in route.keyframes[idx]]
            keyframes = encode_chosen(slot, offsets)
            kf_source = "router"
        else:
            keyframes = slot.keyframes
            kf_source = "pick"
        audio_latent = slot.audio_latent
        split_for_tail = False
        if tail_head is not None and audio_latent is not None and idx == target.index - 1:
            # Predecessor's [head:] is carried by tail_audio; keep [:head] here to avoid duplication.
            audio_latent = audio_latent[..., :tail_head]
            split_for_tail = True
        past_chunks.append(
            ChunkMemory(
                rel_start_frame=slot.start_frame - target.start_frame,
                frames=slot.frames,
                keyframes=keyframes,
                audio_latent=audio_latent,
                text_embed=None,
            )
        )
        past_records.append(
            {
                "slot": idx,
                "rel_start_frame": slot.start_frame - target.start_frame,
                "keyframe_offsets": [offset for _, offset in keyframes],
                "keyframe_source": kf_source,
                "audio_split_for_tail": split_for_tail,
            }
        )
    context = MemoryContext(past=past_chunks, future=[], tail=tail, tail_audio=tail_audio)
    record = {"past": past_records, "boundary_tail": tail_record}
    return context, record


# -- routing helpers -----------------------------------------------------------


def resolve_replay_route_path(replay_dir: pathlib.Path, case_id: str, step_idx: int) -> pathlib.Path:
    candidates = [
        replay_dir / case_id / "routing" / f"step_{step_idx:02d}" / "route.json",
        replay_dir / "samples" / case_id / "routing" / f"step_{step_idx:02d}" / "route.json",
        replay_dir / "routing" / f"step_{step_idx:02d}" / "route.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no replay route.json for {case_id} step {step_idx} under {replay_dir} "
        f"(checked {[str(p) for p in candidates]})"
    )


def route_for_slot(
    slots: list[Slot],
    target: Slot,
    *,
    args,
    agent: GDMARoutingAgent | None,
    case_dir: pathlib.Path,
    case_id: str,
):
    history = [s for s in slots if s.ready and s.index < target.index]
    if not history:
        return None, None

    if args.replay_routing_dir is not None:
        route_path = resolve_replay_route_path(args.replay_routing_dir, case_id, target.index)
        route = load_replay_route(
            route_path,
            target_chunk_id=target.index,
            available_chunk_ids=[s.index for s in history],
            max_memory_chunks=args.max_memory_chunks,
            slot_frames_by_id={s.index: len(s.video) for s in history},
        )
        # Mirror replayed route artifact into this run's routing directory for Contract 2.
        step_dir = case_dir / "routing" / f"step_{target.index:02d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "route.json").write_text(
            json.dumps(route.record(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        meta = {
            "schema_version": "omni-history-route-v2",
            "protocol": "offline_replay",
            "target_chunk_id": target.index,
            "candidate_ids": [s.index for s in history],
            "selected_chunk_ids": list(route.selected_chunk_ids),
            "forced_selection": len(history) <= args.max_memory_chunks,
            "keyframe_per_shot": route.record()["keyframe_per_shot"],
            "replayed_from": str(route_path),
        }
        (step_dir / "call_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"[cinelong] {case_id} slot {target.index}: replayed route {list(route.selected_chunk_ids)}",
            flush=True,
        )
        return route, meta

    if agent is None:
        return None, None

    routing_dir = case_dir / "routing" / f"step_{target.index:02d}"
    missing_cands = [s.index for s in history if s.candidates is None]
    if missing_cands:
        raise RuntimeError(
            f"{case_id} slot {target.index}: history slots {missing_cands} have no candidate frames"
        )
    cards, evidence_by_chunk = [], {}
    for slot in history:
        refs = tuple(
            CandidateRef(
                shot=frame.shot,
                frame=frame.offset,
                sec_in_chunk=frame.sec_in_chunk,
                path=frame.path,
                sha256=frame.sha256,
            )
            for frame in slot.candidates.kept
        )
        cards.append(
            HistoryChunkCard(
                chunk_id=slot.index,
                start_sec=slot.start_frame / args.fps,
                end_sec=(slot.start_frame + slot.frames) / args.fps,
                caption=slot.caption,
                detected_shot_count=len(slot.shots),
                candidates=refs,
            )
        )
        evidence_by_chunk[slot.index] = image_evidence(slot.index, refs)

    request = HistoryRoutingRequest(
        target=TargetBrief(
            chunk_id=target.index,
            prompt=target.caption,
            start_sec=target.start_frame / args.fps,
            frames=target.frames,
        ),
        history=tuple(cards),
        max_memory_chunks=args.max_memory_chunks,
        story_context=tuple(
            StoryBeat(
                chunk_id=slot.index,
                start_sec=slot.start_frame / args.fps,
                end_sec=(slot.start_frame + slot.frames) / args.fps,
                caption=slot.caption,
            )
            for slot in history
        ),
    )
    reused = load_persisted_route(
        routing_dir, request, backend_config=agent.config_identity()
    )
    if reused is not None:
        print(
            f"[cinelong] {case_id} slot {target.index}: reusing verified route "
            f"{list(reused.selected_chunk_ids)}",
            flush=True,
        )
        return reused, {
            "reused_from_disk": True,
            "selected_chunk_ids": list(reused.selected_chunk_ids),
            "keyframe_per_shot": reused.record()["keyframe_per_shot"],
        }

    route, meta, _ = agent.route(
        request,
        evidence_by_chunk,
        persist_dir=routing_dir,
        parallel=args.router_parallel,
    )
    print(
        f"[cinelong] {case_id} slot {target.index}: {meta['calls']} routing calls "
        f"({meta['images_sent']} frames, {args.router_parallel}-way) in "
        f"{meta['total_latency_sec']:.1f}s -> {list(route.selected_chunk_ids)}",
        flush=True,
    )
    return route, meta


# -- single-slot execution & case finalization ---------------------------------


def _effective_modes(args) -> tuple[str, str]:
    """Resolve and validate ``(keyframe_pick, keyframe_candidates)`` from CLI flags."""
    if args.replay_routing_dir is not None:
        pick = "shot_agent" if args.keyframe_pick == "auto" else args.keyframe_pick
        cand_mode = (
            "storymem"
            if (args.keyframe_candidates == "auto" and pick == "shot_top_quality")
            else ("none" if args.keyframe_candidates == "auto" else args.keyframe_candidates)
        )
    elif args.memory_selection == "router":
        pick = "shot_agent" if args.keyframe_pick == "auto" else args.keyframe_pick
        cand_mode = "storymem" if args.keyframe_candidates == "auto" else args.keyframe_candidates
    elif args.memory_selection in ("recent", "random"):
        pick = "shot_mid" if args.keyframe_pick == "auto" else args.keyframe_pick
        cand_mode = (
            "storymem"
            if (args.keyframe_candidates == "auto" and pick == "shot_top_quality")
            else ("none" if args.keyframe_candidates == "auto" else args.keyframe_candidates)
        )
    else:
        pick = "shot_mid" if args.keyframe_pick == "auto" else args.keyframe_pick
        cand_mode = "none" if args.keyframe_candidates == "auto" else args.keyframe_candidates

    if pick == "shot_agent" and args.memory_selection != "router" and args.replay_routing_dir is None:
        raise ValueError(
            "--keyframe-pick shot_agent requires --memory-selection router or --replay-routing-dir"
        )
    if pick == "shot_top_quality" and cand_mode != "storymem":
        raise ValueError("--keyframe-pick shot_top_quality requires --keyframe-candidates storymem")
    if args.memory_selection == "router" and args.replay_routing_dir is None and cand_mode != "storymem":
        raise ValueError("--memory-selection router requires --keyframe-candidates storymem")
    return pick, cand_mode


def _postprocess_generated_slot(
    pipe: MiniMaxH3Pipeline,
    slot: Slot,
    video: list[Image.Image],
    audio: torch.Tensor,
    audio_latent: torch.Tensor,
    *,
    args,
    canvas: tuple[int, int],
    keyframe_dir: pathlib.Path,
    pick_mode: str,
    candidate_mode: str,
    embedder,
    scorer,
    is_last_slot: bool,
) -> None:
    slot.video = video
    slot.audio = audio
    slot.audio_latent = audio_latent.detach().cpu()

    # Shot detection, candidate extraction, and memory encodings are only needed if
    # subsequent chunks may attend to this slot (or for uniform record metadata).
    if not is_last_slot:
        slot.shots = detect_shot_spans(
            video,
            threshold=args.shot_threshold,
            min_scene_len=args.shot_min_frames,
        )
        if candidate_mode == "storymem":
            slot.candidates = build_chunk_candidates(
                video,
                thin_shots(slot.shots, args.max_keyframes_per_chunk),
                chunk_id=slot.index,
                caption=slot.caption,
                directory=keyframe_dir / f"slot{slot.index:02d}_candidates",
                fps=args.fps,
                embedder=embedder,
                scorer=scorer,
                frame_stride=args.candidate_frame_stride,
                clip_threshold=args.candidate_clip_threshold,
                clip_threshold_step=args.candidate_clip_threshold_step,
                shot_budget_sec=args.candidate_shot_budget_sec,
                max_per_shot=args.candidate_max_per_shot,
                chunk_budget_sec=args.candidate_chunk_budget_sec,
                max_per_chunk=args.candidate_max_per_chunk,
                hps_drop_margin=args.hpsv3_drop_margin,
                jpeg_quality=args.evidence_jpeg_quality,
            )
            write_candidates(
                slot.candidates,
                keyframe_dir / f"slot{slot.index:02d}_candidates.json",
            )

        if pick_mode == "shot_mid":
            offsets = [s.middle for s in thin_shots(slot.shots, args.max_keyframes_per_chunk)]
        elif pick_mode == "shot_top_quality":
            if slot.candidates is None:
                raise RuntimeError("--keyframe-pick shot_top_quality requires storymem candidates")
            offsets = slot.candidates.best_offset_per_shot()
        elif pick_mode == "time_mid":
            offsets = [len(video) // 2]
        else:
            # shot_agent encodes router-selected frames lazily per target in assemble_memory_context.
            offsets = []

        if offsets:
            slot.keyframes = encode_offsets(
                pipe,
                video,
                canvas,
                offsets,
                cache=slot.encoded,
                save_to=keyframe_dir,
                tag=f"slot{slot.index:02d}",
            )
        if args.tail_clips > 0:
            slot.tail_latent = encode_tail_latent(pipe, video, canvas, args.tail_clips)
    slot.state = "gen"


def _invoke_pipe(
    pipe: MiniMaxH3Pipeline,
    slot: Slot,
    memory: MemoryContext | None,
    *,
    args,
    canvas: tuple[int, int],
    slot_seed: int,
    kfmem_cfg: KeyframeMemoryConfig | None,
) -> tuple[list[Image.Image], torch.Tensor, torch.Tensor, dict, int | None]:
    height, width = canvas
    prev_cfg = getattr(pipe, "keyframe_memory", None)
    pipe.keyframe_memory = kfmem_cfg if memory is not None else None
    try:
        call_kwargs = dict(
            height=height,
            width=width,
            num_frames=slot.frames,
            num_inference_steps=args.steps,
            seed=slot_seed,
            audio_seed=slot_seed + 1,
            cfg_scale=args.cfg_scale,
            flow_shift=args.flow_shift,
            audio_flow_shift=args.audio_flow_shift,
            keyframe_memory_context=memory,
            keyframe_noise_generator=torch.Generator("cpu").manual_seed(slot_seed + 2),
            return_latents=True,
        )
        if slot.text_embed is not None:
            call_kwargs["prompt"] = None
            call_kwargs["text_embedding"] = slot.text_embed["emb"]
            call_kwargs["text_embedding_tags"] = slot.text_embed["tags"]
        else:
            call_kwargs["prompt"] = slot.caption

        result = pipe(**call_kwargs)
    finally:
        pipe.keyframe_memory = prev_cfg

    if isinstance(result, tuple) and len(result) == 4:
        video, audio, _video_latents, audio_latents = result
    elif isinstance(result, tuple) and len(result) == 3:
        video, audio, _video_latents = result
        audio_latents = getattr(pipe, "_last_audio_latents", None)
    else:
        video, audio = result
        audio_latents = getattr(pipe, "_last_audio_latents", None)

    if audio_latents is None:
        audio_latents = encode_waveform(pipe, audio, AUDIO_SAMPLE_RATE)
    else:
        audio_latents = audio_latents.detach().cpu()

    report = dict(getattr(pipe, "_last_keyframe_memory_report", None) or {})
    seq_len = getattr(pipe, "_last_packed_seq_len", None)
    if seq_len == 0:
        seq_len = None
    return video, audio, audio_latents, report, seq_len


def _make_slot_record(
    slot: Slot,
    *,
    output_frames: int,
    state: str,
    seq_len: int | None,
    report: dict,
    audio_latent: torch.Tensor,
    audio: torch.Tensor,
    backbone: str,
    cache_state: str | None,
    memory_record: dict,
    seconds: float,
    peak_vram_gib: float | None,
) -> dict:
    return {
        "index": slot.index,
        "start_frame": slot.start_frame,
        "frames": slot.frames,
        "output_frames": int(output_frames),
        "state": state,
        "seq_len": None if seq_len is None else int(seq_len),
        "keyframe_rows": int(report.get("keyframe_rows", 0)),
        "boundary_tail_rows": int(report.get("boundary_tail_rows", 0)),
        "audio_frames": int(audio_latent.shape[-1]),
        "audio_samples": int(audio.shape[-1]),
        "chunk_mp4": f"chunk_{slot.index:02d}.mp4",
        "backbone": backbone,
        "chunk0_cache": cache_state,
        "selected_chunk_ids": [entry["slot"] for entry in memory_record.get("past", [])],
        "memory": memory_record,
        "detected_shots": [[s.start, s.end] for s in slot.shots],
        "seconds": round(seconds, 2),
        "peak_vram_gib": peak_vram_gib,
    }


def run_slot(
    pipe: MiniMaxH3Pipeline,
    slots: list[Slot],
    slot_idx: int,
    *,
    args,
    case_id: str,
    case_dir: pathlib.Path,
    canvas: tuple[int, int],
    pick_mode: str,
    candidate_mode: str,
    kfmem_cfg: KeyframeMemoryConfig,
    agent: GDMARoutingAgent | None,
    embedder,
    scorer,
    chunk0_cache: Chunk0Cache | None,
    base_model_paths: list[str],
    processor_path: str | None,
    on_base: bool,
) -> dict:
    slot = slots[slot_idx]
    keyframe_dir = case_dir / "keyframes"

    if slot_idx > 0:
        prev = slots[slot_idx - 1]
        slot.start_frame = prev.start_frame + len(prev.video)

    def encode_chosen(src_slot: Slot, offsets: list[int]):
        return encode_offsets(
            pipe,
            src_slot.video,
            canvas,
            offsets,
            cache=src_slot.encoded,
            save_to=keyframe_dir,
            tag=f"slot{src_slot.index:02d}router",
        )

    route, route_meta = (None, None)
    if slot_idx > 0 and (args.replay_routing_dir is not None or agent is not None):
        route, route_meta = route_for_slot(
            slots,
            slot,
            args=args,
            agent=agent,
            case_dir=case_dir,
            case_id=case_id,
        )

    if slot_idx == 0:
        memory = None
        memory_record = {"past": [], "boundary_tail": None}
    else:
        memory, memory_record = assemble_memory_context(
            slots,
            slot,
            args=args,
            case_id=case_id,
            route=route,
            encode_chosen=encode_chosen,
            pick_mode=pick_mode,
        )

    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    slot_seed = args.seed + slot.index
    cache_key = None
    cache_state = None
    cached = None
    te_sha = text_embed_digest(slot.text_embed)

    if slot_idx == 0 and on_base:
        if chunk0_cache is not None:
            cache_key = chunk0_cache_key(
                base_model_paths=base_model_paths,
                processor_path=processor_path,
                prompt=slot.caption,
                frames=slot.frames,
                canvas=canvas,
                steps=args.steps,
                seed=slot_seed,
                video_shift=args.flow_shift,
                audio_shift=args.audio_flow_shift,
                fps=args.fps,
                cfg_scale=args.cfg_scale,
                slot_index=slot.index,
                text_embed_sha256=te_sha,
            )
            cached = chunk0_cache.load(
                case_id,
                slot.index,
                cache_key,
                device="cpu",
                dtype=pipe.torch_dtype,
            )
            if cached is not None:
                cache_state = "hit"
        if cached is None and args.legacy_chunk0_cache is not None:
            helper_cache = chunk0_cache or Chunk0Cache(args.legacy_chunk0_cache, write=False)
            cached = helper_cache.load_legacy(
                args.legacy_chunk0_cache,
                case_id,
                slot.index,
                prompt=slot.caption,
                frames=slot.frames,
                canvas=canvas,
                steps=args.steps,
                seed=slot_seed,
                video_shift=args.flow_shift,
                audio_shift=args.audio_flow_shift,
                fps=args.fps,
                cfg_scale=args.cfg_scale,
                base_model_paths=base_model_paths,
                text_embed_sha256=te_sha,
                device="cpu",
                dtype=pipe.torch_dtype,
            )
            if cached is not None:
                # Keep legacy cache strictly read-only; never stamp v2 provenance onto legacy hits.
                cache_state = "legacy_hit"

    if cached is not None:
        video, audio, audio_latent = cached
        report, seq_len = {}, None
        slot_state = "cached"
        print(
            f"[cinelong] {case_id} slot {slot.index}: chunk0 cache {cache_state} ({len(video)}f)",
            flush=True,
        )
    else:
        video, audio, audio_latent, report, seq_len = _invoke_pipe(
            pipe,
            slot,
            memory,
            args=args,
            canvas=canvas,
            slot_seed=slot_seed,
            kfmem_cfg=kfmem_cfg,
        )
        slot_state = "ok"
        if chunk0_cache is not None and cache_key is not None:
            chunk0_cache.store(
                case_id,
                slot.index,
                cache_key,
                video=video,
                audio=audio,
                audio_latent=audio_latent,
            )
            cache_state = "stored"

    case_dir.mkdir(parents=True, exist_ok=True)
    write_checked(video, audio, case_dir / f"chunk_{slot.index:02d}.mp4", fps=args.fps)

    _postprocess_generated_slot(
        pipe,
        slot,
        video,
        audio,
        audio_latent,
        args=args,
        canvas=canvas,
        keyframe_dir=keyframe_dir,
        pick_mode=pick_mode,
        candidate_mode=candidate_mode,
        embedder=embedder,
        scorer=scorer,
        is_last_slot=(slot_idx == len(slots) - 1),
    )

    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else None
    )
    elapsed = time.time() - started
    slot_rec = _make_slot_record(
        slot,
        output_frames=len(video),
        state=slot_state,
        seq_len=seq_len,
        report=report,
        audio_latent=audio_latent,
        audio=audio,
        backbone="base" if on_base else "lora",
        cache_state=cache_state,
        memory_record=memory_record,
        seconds=elapsed,
        peak_vram_gib=peak_vram,
    )
    if route_meta is not None:
        slot_rec["routing"] = route_meta
    slot.slot_record = slot_rec

    print(
        f"[cinelong] {case_id} slot {slot.index} ({slot.index + 1}/{len(slots)}): "
        f"{len(video)}f seq={seq_len} backbone={slot_rec['backbone']} "
        f"past={len(memory_record['past'])} kf_rows={slot_rec['keyframe_rows']} "
        f"tail_rows={slot_rec['boundary_tail_rows']} {elapsed:.1f}s peak={peak_vram}GiB",
        flush=True,
    )
    return slot_rec


def finalize_case(
    case_id: str,
    case_dir: pathlib.Path,
    slots: list[Slot],
    *,
    args,
    canvas: tuple[int, int],
    agent: GDMARoutingAgent | None,
) -> dict:
    """Stitch ``rollout.mp4`` and write canonical Contract 2 ``rollout.json``."""
    all_frames: list[Image.Image] = []
    all_waveforms: list[torch.Tensor] = []
    slot_records: list[dict] = []

    cursor = 0
    for slot in slots:
        assert slot.slot_record is not None
        rec = dict(slot.slot_record)
        rec["start_frame"] = cursor
        rec["output_frames"] = len(slot.video)
        cursor += len(slot.video)
        slot_records.append(rec)
        all_frames.extend(slot.video)
        all_waveforms.append(fit_audio(slot.audio, len(slot.video), args.fps))

    stitched_frames = sum(r["output_frames"] for r in slot_records)
    assert stitched_frames == len(all_frames)

    if not args.skip_stitch:
        stitched_audio = torch.cat(all_waveforms, dim=-1) if all_waveforms else None
        write_checked(all_frames, stitched_audio, case_dir / "rollout.mp4", fps=args.fps)

    payload = {
        "case_id": case_id,
        "seed": int(args.seed),
        "fps": int(args.fps),
        "height": int(canvas[0]),
        "width": int(canvas[1]),
        "stitched_frames": int(stitched_frames),
        "slots": slot_records,
        "steps": int(args.steps),
        "cfg_scale": float(args.cfg_scale),
        "video_shift": float(args.flow_shift),
        "audio_shift": float(args.audio_flow_shift),
        "memory_selection": args.memory_selection,
        "max_memory_chunks": int(args.max_memory_chunks),
        "empty_memory_backbone": args.empty_memory_backbone,
        "boundary_tail": (
            {
                "clips": int(args.tail_clips),
                "pixel_frames": tail_pixel_frames(args.tail_clips),
                "latent_frames": tail_latent_frames(args.tail_clips),
            }
            if args.tail_clips > 0
            else None
        ),
        "router_backend": None if agent is None else agent.backend.describe(),
        "lora_path": None if args.lora_path is None else str(args.lora_path),
        "replay_routing_dir": (
            None if args.replay_routing_dir is None else str(args.replay_routing_dir)
        ),
    }
    (case_dir / "rollout.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[cinelong] {case_id}: finalized {stitched_frames} frames "
        f"({stitched_frames / args.fps:.2f}s) -> {case_dir / 'rollout.mp4'}",
        flush=True,
    )
    return payload


# -- CLI parsing & orchestration -----------------------------------------------


def _parse_empty_retry(value: str) -> int:
    val = int(value)
    if val < 0:
        raise argparse.ArgumentTypeError("--router-empty-retry must be >= 0")
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Input prompts
    parser.add_argument("--csv", type=pathlib.Path, default=None, help="Benchmark CSV file.")
    parser.add_argument(
        "--prompts-json",
        type=pathlib.Path,
        default=None,
        help="JSON file containing a list of chunk prompt strings (single ad-hoc case).",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Specify chunk prompt(s) directly on the CLI (repeat for multiple chunks).",
    )
    parser.add_argument("--case-id", default="case_001", help="Case ID for --prompts-json / --prompt.")
    parser.add_argument("--cases", default=None, help="Comma-separated case IDs to run from --csv.")
    parser.add_argument("--limit", type=int, default=0, help="Max cases to run (0 = all).")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-chunks", type=int, default=0, help="Max chunks per case (0 = all).")
    parser.add_argument("--default-frames", type=int, default=DEFAULT_CHUNK_FRAMES)
    parser.add_argument("--continue-tag", default="keep", choices=CONTINUE_TAG_MODES)

    # Model & output paths
    parser.add_argument("--base-model-dir", type=pathlib.Path, default=None, help="Local MiniMax-H3 FL2VA dir.")
    parser.add_argument("--base-model-id", default="MiniMax/MiniMax-H3", help="ModelScope/HF model ID.")
    parser.add_argument("--lora-path", type=pathlib.Path, default=None, help="Exported CineLong LoRA .safetensors.")
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True, help="Output root (<out>/<case_id>/).")
    parser.add_argument("--text-embed-root", type=pathlib.Path, default=None, help="Optional cached t2va TE root.")
    parser.add_argument("--low-vram", action="store_true", help="Enable DiffSynth CPU offload & VRAM management.")
    parser.add_argument(
        "--vram-limit",
        type=float,
        default=None,
        help="Optional VRAM budget in GiB (implies --low-vram; e.g., 64 for safe 345f inference on 80 GB GPUs).",
    )
    parser.add_argument("--device", default="cuda")

    # Paper-aligned inference & memory defaults
    parser.add_argument("--memory-selection", default="router", choices=MEMORY_SELECTIONS)
    parser.add_argument("--max-memory-chunks", type=int, default=2)
    parser.add_argument("--memory-selection-seed", type=int, default=42)
    parser.add_argument("--tail-clips", type=int, default=1)
    parser.add_argument("--max-keyframes-per-chunk", type=int, default=12)
    parser.add_argument("--empty-memory-backbone", default="base", choices=EMPTY_MEMORY_BACKBONES)
    parser.add_argument("--keyframe-pick", default="auto", choices=KEYFRAME_PICKS)
    parser.add_argument("--keyframe-candidates", default="auto", choices=KEYFRAME_CANDIDATE_MODES)

    # Sampling geometry & schedule
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--flow-shift", "--video-shift", dest="flow_shift", type=float, default=12.0)
    parser.add_argument(
        "--audio-flow-shift", "--audio-shift", dest="audio_flow_shift", type=float, default=3.0
    )
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--fps", type=int, default=FRAME_RATE)
    parser.add_argument("--seed", type=int, default=20260911)

    # Shot detection & CLIP/HPSv3 candidate extraction
    parser.add_argument("--shot-threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--shot-min-frames", type=int, default=DEFAULT_MIN_SCENE_LEN)
    parser.add_argument("--clip-model-path", default=DEFAULT_CLIP_MODEL_ID)
    parser.add_argument("--hpsv3-url", default=None, help="Optional local HPSv3 server URL (e.g. http://127.0.0.1:8712).")
    parser.add_argument("--hpsv3-timeout", type=float, default=600.0)
    parser.add_argument("--candidate-frame-stride", type=int, default=DEFAULT_FRAME_STRIDE)
    parser.add_argument("--candidate-clip-threshold", type=float, default=DEFAULT_CLIP_THRESHOLD)
    parser.add_argument(
        "--candidate-clip-threshold-step", type=float, default=DEFAULT_CLIP_THRESHOLD_STEP
    )
    parser.add_argument("--candidate-shot-budget-sec", type=float, default=DEFAULT_SHOT_BUDGET_SEC)
    parser.add_argument("--candidate-max-per-shot", type=int, default=DEFAULT_MAX_PER_SHOT)
    parser.add_argument("--candidate-chunk-budget-sec", type=float, default=DEFAULT_CHUNK_BUDGET_SEC)
    parser.add_argument("--candidate-max-per-chunk", type=int, default=DEFAULT_MAX_PER_CHUNK)
    parser.add_argument("--hpsv3-drop-margin", type=float, default=DEFAULT_HPS_DROP_MARGIN)
    parser.add_argument("--evidence-jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    parser.add_argument("--evidence-max-images", type=int, default=MAX_EVIDENCE_IMAGES)

    # GDMA router & replay
    parser.add_argument("--router-backend", default="openai_api", choices=ROUTER_BACKENDS)
    parser.add_argument("--router-base-url", default=None, help="OpenAI-compatible base URL (default: OPENAI_BASE_URL or https://api.openai.com/v1).")
    parser.add_argument(
        "--router-model",
        default=None,
        help=f"Router VLM model ID (default: {DEFAULT_ROUTER_MODEL} for openai_api, server model for local_vlm).",
    )
    parser.add_argument("--router-api-key-env", default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--local-router-url", default=None, help="Local VLM server URL (e.g. http://127.0.0.1:8711).")
    parser.add_argument("--router-temperature", type=float, default=None, help="Omitted from request JSON when unset.")
    parser.add_argument("--router-timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--router-max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--router-parallel", type=int, default=DEFAULT_PARALLEL)
    parser.add_argument(
        "--router-empty-retry",
        nargs="?",
        const=2,
        default=0,
        type=_parse_empty_retry,
        help="Optional retries on empty/length-truncated VLM responses (default: 0).",
    )
    parser.add_argument(
        "--router-timeout-drop-temperature",
        action="store_true",
        help="On timeout when --router-temperature is set, omit temperature on retries.",
    )
    parser.add_argument(
        "--replay-routing-dir",
        type=pathlib.Path,
        default=None,
        help="Replay recorded routing/step_XX/route.json verbatim without calling an external VLM API.",
    )

    # Chunk 0 caching & stitching
    parser.add_argument("--chunk0-cache", type=pathlib.Path, default=None)
    parser.add_argument("--chunk0-cache-mode", default="rw", choices=("rw", "read"))
    parser.add_argument(
        "--legacy-chunk0-cache",
        type=pathlib.Path,
        default=None,
        help="Optional read-only fallback dir for legacy <dir>/<case_id>/slot00_*/ caches.",
    )
    parser.add_argument("--skip-stitch", action="store_true")
    return parser


def build_tools(args, candidate_mode: str):
    agent = None
    if args.memory_selection == "router" and args.replay_routing_dir is None:
        backend = make_backend(
            args.router_backend,
            model=args.router_model,
            base_url=args.router_base_url,
            api_key_env=args.router_api_key_env,
            local_router_url=args.local_router_url,
            timeout=args.router_timeout,
            temperature=args.router_temperature,
            max_images=args.evidence_max_images,
        )
        if hasattr(backend, "probe_health"):
            health = backend.probe_health()
            print(
                f"[cinelong] local router ready: fingerprint={health.get('fingerprint')} "
                f"model_path={health.get('model_path')}",
                flush=True,
            )
        agent = GDMARoutingAgent(
            backend,
            max_retries=args.router_max_retries,
            parallel=args.router_parallel,
            empty_retry=args.router_empty_retry,
            timeout_drop_temperature=args.router_timeout_drop_temperature,
        )

    embedder = None
    scorer = None
    if candidate_mode == "storymem":
        if args.candidate_max_per_chunk > args.evidence_max_images:
            raise ValueError(
                f"--candidate-max-per-chunk ({args.candidate_max_per_chunk}) exceeds "
                f"--evidence-max-images ({args.evidence_max_images})"
            )
        if args.hpsv3_url:
            scorer = HPSv3Client(args.hpsv3_url, timeout=args.hpsv3_timeout)
            health = scorer.health()
            print(
                f"[cinelong] hpsv3 scorer ready: {health.get('fingerprint')} "
                f"transformers={health.get('transformers')}",
                flush=True,
            )
        embedder = ClipEmbedder(args.clip_model_path, device=args.device)
    return agent, embedder, scorer


def load_cases(args) -> "OrderedDict[str, list[dict]]":
    if args.csv is not None:
        return read_cases_csv(args.csv)
    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))
        if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
            raise ValueError("--prompts-json must be a JSON list of prompt strings")
        return read_cases_from_prompts(prompts, case_id=args.case_id, frames=args.default_frames)
    if args.prompt:
        return read_cases_from_prompts(
            list(args.prompt), case_id=args.case_id, frames=args.default_frames
        )
    raise ValueError("provide one of --csv, --prompts-json, or --prompt")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if int(args.fps) != FRAME_RATE:
        raise ValueError(
            f"MiniMax-H3 FL2VA uses a fixed {FRAME_RATE} fps temporal grid; got --fps {args.fps}"
        )
    if args.text_embed_root is not None and float(args.cfg_scale) != 1.0:
        raise ValueError(
            f"--text-embed-root requires --cfg-scale 1.0 (got --cfg-scale {args.cfg_scale}); "
            f"omit --text-embed-root to encode positive and negative prompts online for CFG != 1."
        )

    cases = load_cases(args)
    case_ids = select_case_ids(cases, args)
    if not case_ids:
        print("[cinelong] no cases selected for this shard", flush=True)
        return 0

    pick_mode, candidate_mode = _effective_modes(args)
    agent, embedder, scorer = build_tools(args, candidate_mode)
    base_model_paths, processor_path = collect_base_model_paths(args)
    chunk0_cache = (
        Chunk0Cache(args.chunk0_cache, write=(args.chunk0_cache_mode == "rw"))
        if args.chunk0_cache is not None
        else None
    )

    pipe = load_pipeline(args)
    vram_managed = bool(pipe.check_vram_management_state())
    kfmem_cfg = KeyframeMemoryConfig(
        use_keyframe=(args.memory_selection != "none"),
        use_history_audio=(args.memory_selection != "none"),
        use_history_prompt=False,
        rope_mode="real",
        include_successors=False,
        boundary_tail_clips=args.tail_clips,
    )
    norm_h, norm_w, _ = pipe.check_resize_height_width(args.height, args.width, DEFAULT_CHUNK_FRAMES)
    if (int(norm_h), int(norm_w)) != (int(args.height), int(args.width)):
        print(
            f"[cinelong] normalized canvas from {args.height}x{args.width} to "
            f"{int(norm_h)}x{int(norm_w)} (MiniMax-H3 32px grid)",
            flush=True,
        )
    canvas = (int(norm_h), int(norm_w))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare slots and optional cached text embeddings for each case.
    prepared: dict[str, tuple[pathlib.Path, list[Slot]]] = {}
    statuses: dict[str, dict] = {}
    for case_id in case_ids:
        try:
            rows = cases[case_id]
            if args.max_chunks and args.max_chunks > 0:
                rows = rows[: args.max_chunks]
            slots = build_slots(
                rows, continue_tag=args.continue_tag, default_frames=args.default_frames
            )
            if args.text_embed_root is not None:
                for slot in slots:
                    slot.text_embed = load_cached_text_embedding(
                        slot.caption, args.text_embed_root, f"{case_id}_s{slot.index:02d}"
                    )
            prepared[case_id] = (args.output_dir / case_id, slots)
        except Exception as exc:  # noqa: BLE001
            statuses[case_id] = {"status": "failed", "stage": "prepare", "error": str(exc)}
            print(f"[cinelong] ERROR preparing {case_id}: {exc}", file=sys.stderr, flush=True)

    any_continuation = any(len(slots) > 1 for _, slots in prepared.values())
    lora_loaded = False

    if vram_managed or args.empty_memory_backbone == "lora":
        # Hotload mode (pipe.clear_lora / pipe.load_lora per case) or LoRA-only mode.
        if args.empty_memory_backbone == "lora" and args.lora_path is not None:
            load_lora_checked(pipe, args.lora_path, alpha=args.lora_alpha)
            lora_loaded = True

        for case_id in list(prepared.keys()):
            case_dir, slots = prepared.pop(case_id)
            try:
                if args.empty_memory_backbone == "base":
                    if lora_loaded:
                        pipe.clear_lora()
                        lora_loaded = False
                    run_slot(
                        pipe,
                        slots,
                        0,
                        args=args,
                        case_id=case_id,
                        case_dir=case_dir,
                        canvas=canvas,
                        pick_mode=pick_mode,
                        candidate_mode=candidate_mode,
                        kfmem_cfg=kfmem_cfg,
                        agent=agent,
                        embedder=embedder,
                        scorer=scorer,
                        chunk0_cache=chunk0_cache,
                        base_model_paths=base_model_paths,
                        processor_path=processor_path,
                        on_base=True,
                    )
                    if len(slots) > 1 and args.lora_path is not None and not lora_loaded:
                        load_lora_checked(pipe, args.lora_path, alpha=args.lora_alpha)
                        lora_loaded = True
                    start_idx = 1
                else:
                    start_idx = 0

                for idx in range(start_idx, len(slots)):
                    run_slot(
                        pipe,
                        slots,
                        idx,
                        args=args,
                        case_id=case_id,
                        case_dir=case_dir,
                        canvas=canvas,
                        pick_mode=pick_mode,
                        candidate_mode=candidate_mode,
                        kfmem_cfg=kfmem_cfg,
                        agent=agent,
                        embedder=embedder,
                        scorer=scorer,
                        chunk0_cache=chunk0_cache,
                        base_model_paths=base_model_paths,
                        processor_path=processor_path,
                        on_base=(args.lora_path is None),
                    )
                finalize_case(case_id, case_dir, slots, args=args, canvas=canvas, agent=agent)
                statuses[case_id] = {"status": "ok", "chunks": len(slots)}
            except Exception as exc:  # noqa: BLE001
                statuses[case_id] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                print(
                    f"[cinelong] ERROR in case {case_id}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                release_case_slots(slots)
    else:
        # Full-VRAM mode (no VRAM management): fuse LoRA ONCE after all Chunk 0 runs complete.
        phase2_cases: list[str] = []
        for case_id in list(prepared.keys()):
            case_dir, slots = prepared[case_id]
            try:
                run_slot(
                    pipe,
                    slots,
                    0,
                    args=args,
                    case_id=case_id,
                    case_dir=case_dir,
                    canvas=canvas,
                    pick_mode=pick_mode,
                    candidate_mode=candidate_mode,
                    kfmem_cfg=kfmem_cfg,
                    agent=agent,
                    embedder=embedder,
                    scorer=scorer,
                    chunk0_cache=chunk0_cache,
                    base_model_paths=base_model_paths,
                    processor_path=processor_path,
                    on_base=True,
                )
                if len(slots) == 1:
                    finalize_case(case_id, case_dir, slots, args=args, canvas=canvas, agent=agent)
                    statuses[case_id] = {"status": "ok", "chunks": 1}
                    release_case_slots(slots)
                    prepared.pop(case_id, None)
                else:
                    phase2_cases.append(case_id)
            except Exception as exc:  # noqa: BLE001
                statuses[case_id] = {
                    "status": "failed",
                    "stage": "chunk0",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                print(
                    f"[cinelong] ERROR in case {case_id} (chunk 0): {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                release_case_slots(slots)
                prepared.pop(case_id, None)

        if phase2_cases and any_continuation and args.lora_path is not None:
            load_lora_checked(pipe, args.lora_path, alpha=args.lora_alpha, expected_modules=200)

        for case_id in phase2_cases:
            case_dir, slots = prepared.pop(case_id)
            try:
                for idx in range(1, len(slots)):
                    run_slot(
                        pipe,
                        slots,
                        idx,
                        args=args,
                        case_id=case_id,
                        case_dir=case_dir,
                        canvas=canvas,
                        pick_mode=pick_mode,
                        candidate_mode=candidate_mode,
                        kfmem_cfg=kfmem_cfg,
                        agent=agent,
                        embedder=embedder,
                        scorer=scorer,
                        chunk0_cache=chunk0_cache,
                        base_model_paths=base_model_paths,
                        processor_path=processor_path,
                        on_base=(args.lora_path is None),
                    )
                finalize_case(case_id, case_dir, slots, args=args, canvas=canvas, agent=agent)
                statuses[case_id] = {"status": "ok", "chunks": len(slots)}
            except Exception as exc:  # noqa: BLE001
                statuses[case_id] = {
                    "status": "failed",
                    "stage": "continuation",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                print(
                    f"[cinelong] ERROR in case {case_id}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                release_case_slots(slots)

    failed = [cid for cid, st in statuses.items() if st.get("status") != "ok"]
    summary = {
        "total": len(case_ids),
        "succeeded": len(case_ids) - len(failed),
        "failed": len(failed),
        "failed_cases": failed,
        "cases": statuses,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[cinelong] finished: {summary['succeeded']}/{summary['total']} succeeded",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

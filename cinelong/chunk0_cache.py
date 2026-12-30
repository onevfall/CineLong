"""Lossless, atomic cache for base-model Chunk 0 generation outputs.

Chunk 0 has an empty memory bank and is generated on the unmodified MiniMax-H3
FL2VA backbone. Caching its lossless FFV1 RGB pixels, stereo audio waveform,
and audio VAE latent enables deterministic cross-run comparisons and faster
iteration without H.264 re-encoding drift.

Cache keys accept explicit ``base_model_paths`` and ``processor_path`` and are
strictly independent of the current working directory. Writes stage into a
temporary sibling directory and atomically rename into place.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Sequence

import numpy as np
import torch

SCHEMA = "cinelong-chunk0-cache-v2"


def _flatten_paths(paths: Sequence[str | os.PathLike]) -> list[str]:
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise TypeError(
            "base_model_paths must be a sequence of path strings, not a single string"
        )
    flattened: list[str] = []
    for entry in paths:
        if isinstance(entry, (list, tuple)):
            flattened.extend(_flatten_paths(entry))
        elif isinstance(entry, (str, os.PathLike)):
            flattened.append(os.fspath(entry))
        else:
            raise TypeError(f"unsupported path entry type: {type(entry).__name__}")
    return flattened


def _file_identity(path: str | os.PathLike | None) -> str:
    """Return a cwd-independent identity string based on normalized path and byte size.

    For regular files, records ``<normalized_path>:<st_size>``.
    For directories (e.g. a local processor directory), hashes sorted direct
    file names and byte sizes so directory block-size differences never cause
    spurious misses while file edits always invalidate the key.
    """
    if path is None or str(path) == "":
        return "none"
    raw = os.fspath(path)
    norm = os.path.normpath(raw)
    try:
        st = os.stat(raw)
    except OSError:
        return f"{norm}:missing"
    if os.path.isdir(raw):
        digest = hashlib.sha256()
        for name in sorted(os.listdir(raw)):
            child = os.path.join(raw, name)
            try:
                child_stat = os.stat(child)
                size_tag = str(child_stat.st_size) if os.path.isfile(child) else "dir"
            except OSError:
                size_tag = "missing"
            digest.update(f"{name}:{size_tag}\n".encode("utf-8"))
        return f"{norm}:dir:{digest.hexdigest()[:16]}"
    return f"{norm}:{st.st_size}"


def build_key(
    *,
    base_model_paths: Sequence[str | os.PathLike],
    processor_path: str | os.PathLike | None,
    prompt: str,
    frames: int,
    canvas: tuple[int, int],
    steps: int,
    seed: int,
    video_shift: float,
    audio_shift: float,
    fps: int,
    cfg_scale: float = 1.0,
    slot_index: int = 0,
    text_embed_sha256: str | None = None,
) -> dict:
    """Build the content-addressed cache key for one base-model Chunk 0 window."""
    flat_paths = _flatten_paths(base_model_paths)
    return {
        "schema": SCHEMA,
        "base_model": sorted(_file_identity(p) for p in flat_paths),
        "processor": _file_identity(processor_path),
        "slot_index": int(slot_index),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "text_embed_sha256": text_embed_sha256,
        "frames": int(frames),
        "canvas": [int(canvas[0]), int(canvas[1])],
        "steps": int(steps),
        "seed": int(seed),
        "cfg_scale": float(cfg_scale),
        "video_shift": float(video_shift),
        "audio_shift": float(audio_shift),
        "fps": int(fps),
    }


def key_digest(key: dict) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()


def _ffmpeg_executable() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class Chunk0Cache:
    """Content-addressed, atomically written cache for lossless Chunk 0 outputs."""

    def __init__(self, root, *, ffmpeg: str | None = None, write: bool = True):
        self.root = pathlib.Path(root)
        self.ffmpeg = ffmpeg or _ffmpeg_executable()
        self.write = bool(write)

    def entry_dir(self, case_id: str, slot_index: int, key: dict) -> pathlib.Path:
        return self.root / case_id / f"slot{slot_index:02d}_{key_digest(key)[:12]}"

    def load(self, case_id: str, slot_index: int, key: dict, *, device, dtype):
        """Return ``(frames, audio, audio_latent)`` on an exact key match, else ``None``."""
        entry = self.entry_dir(case_id, slot_index, key)
        key_path, video_path, audio_path = (
            entry / "key.json",
            entry / "video.mkv",
            entry / "audio.pt",
        )
        if not (key_path.exists() and video_path.exists() and audio_path.exists()):
            return None
        stored = json.loads(key_path.read_text(encoding="utf-8"))
        if stored != key:
            differing = sorted(
                k for k in set(stored) | set(key) if stored.get(k) != key.get(k)
            )
            raise RuntimeError(
                f"chunk0 cache {entry} digests to this key but disagrees on {differing}; "
                f"remove the corrupted entry rather than trusting it"
            )
        return self._load_entry_files(
            video_path, audio_path, int(key["frames"]), key["canvas"], device=device, dtype=dtype
        )

    def load_legacy(
        self,
        legacy_root,
        case_id: str,
        slot_index: int,
        *,
        prompt: str,
        frames: int,
        canvas: tuple[int, int],
        steps: int,
        seed: int,
        video_shift: float,
        audio_shift: float,
        fps: int,
        cfg_scale: float = 1.0,
        base_model_paths: Sequence[str | os.PathLike] | None = None,
        text_embed_sha256: str | None = None,
        device,
        dtype,
    ):
        """Read-only fallback lookup against a legacy ``<legacy_dir>/<case_id>/slot00_*/`` tree.

        Matches every generation parameter (including ``cfg_scale``, ``text_embed_sha256``
        when recorded, and ``base_model`` file basename+size identities when valid) while
        allowing legacy v1 entries (which only ran ``cfg_scale=1.0``) across host prefixes.
        """
        case_dir = pathlib.Path(legacy_root) / case_id
        if not case_dir.is_dir():
            return None
        wanted_prompt = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        wanted_canvas = [int(canvas[0]), int(canvas[1])]
        expected_base_identities: list[str] | None = None
        expected_basename_sizes: list[tuple[str, str]] | None = None
        if base_model_paths is not None:
            flat_paths = _flatten_paths(base_model_paths)
            expected_base_identities = sorted(_file_identity(p) for p in flat_paths)
            expected_basename_sizes = sorted(
                (os.path.basename(ident.rsplit(":", 1)[0]), ident.rsplit(":", 1)[1])
                for ident in expected_base_identities
                if ":" in ident
            )

        for entry in sorted(case_dir.glob(f"slot{slot_index:02d}_*")):
            key_path, video_path, audio_path = (
                entry / "key.json",
                entry / "video.mkv",
                entry / "audio.pt",
            )
            if not (key_path.exists() and video_path.exists() and audio_path.exists()):
                continue
            try:
                stored = json.loads(key_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            # Strictly verify cfg_scale: legacy v1 entries omitted cfg_scale and only ever ran 1.0.
            stored_cfg = stored.get("cfg_scale")
            if stored_cfg is None:
                if stored.get("schema") != "kfmem-chunk0-cache-v1" or float(cfg_scale) != 1.0:
                    continue
            elif float(stored_cfg) != float(cfg_scale):
                continue

            # Verify cached text embedding digest when present in the stored key or v2 schema.
            if stored.get("schema") == SCHEMA or "text_embed_sha256" in stored:
                if stored.get("text_embed_sha256") != text_embed_sha256:
                    continue

            # Verify model identity when base_model_paths are supplied and stored entries are valid.
            if expected_base_identities is not None:
                stored_base = stored.get("base_model")
                if stored.get("schema") == SCHEMA:
                    if not isinstance(stored_base, list):
                        continue
                    stored_bs = sorted(
                        (os.path.basename(str(s).rsplit(":", 1)[0]), str(s).rsplit(":", 1)[1])
                        for s in stored_base
                        if ":" in str(s)
                    )
                    if stored_bs != expected_basename_sizes:
                        continue
                elif isinstance(stored_base, list) and stored_base:
                    # Legacy v1 had a known string-iteration bug producing single-char ":missing"
                    # entries; only skip basename+size matching for those exact legacy artifacts.
                    has_real_paths = any(
                        ":" in str(s) and not str(s).endswith(":missing") and len(str(s).rsplit(":", 1)[0]) > 1
                        for s in stored_base
                    )
                    if has_real_paths:
                        stored_bs = sorted(
                            (os.path.basename(str(s).rsplit(":", 1)[0]), str(s).rsplit(":", 1)[1])
                            for s in stored_base
                            if ":" in str(s)
                        )
                        if stored_bs != expected_basename_sizes:
                            continue

            if (
                stored.get("prompt_sha256") == wanted_prompt
                and int(stored.get("frames", -1)) == int(frames)
                and list(stored.get("canvas", [])) == wanted_canvas
                and int(stored.get("steps", -1)) == int(steps)
                and int(stored.get("seed", -1)) == int(seed)
                and float(stored.get("video_shift", -1.0)) == float(video_shift)
                and float(stored.get("audio_shift", -1.0)) == float(audio_shift)
                and int(stored.get("fps", -1)) == int(fps)
            ):
                return self._load_entry_files(
                    video_path,
                    audio_path,
                    int(frames),
                    wanted_canvas,
                    device=device,
                    dtype=dtype,
                )
        return None

    def store(
        self,
        case_id: str,
        slot_index: int,
        key: dict,
        *,
        video,
        audio: torch.Tensor,
        audio_latent: torch.Tensor,
    ) -> pathlib.Path | None:
        """Atomically persist ``video``, ``audio``, and ``audio_latent`` via sibling temp dir."""
        if not self.write:
            return None
        entry = self.entry_dir(case_id, slot_index, key)
        entry.parent.mkdir(parents=True, exist_ok=True)
        if (entry / "key.json").exists():
            return entry

        staging = pathlib.Path(
            tempfile.mkdtemp(prefix=f".{entry.name}.tmp-", dir=str(entry.parent))
        )
        try:
            self._write_video(staging / "video.mkv", video, int(key["fps"]))
            torch.save(
                {
                    "audio": audio.detach().cpu(),
                    "audio_latent": audio_latent.detach().cpu(),
                },
                staging / "audio.pt",
            )
            (staging / "key.json").write_text(
                json.dumps(key, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            try:
                os.replace(staging, entry)
            except OSError:
                # Another concurrent worker may have published the identical entry first.
                shutil.rmtree(staging, ignore_errors=True)
                if not (entry / "key.json").exists():
                    raise
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return entry

    def _load_entry_files(self, video_path, audio_path, frames: int, canvas, *, device, dtype):
        video_frames = self._read_video(video_path, frames, canvas)
        try:
            payload = torch.load(audio_path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(audio_path, map_location="cpu")
        audio = payload["audio"].to(device=device)
        audio_latent = payload["audio_latent"].to(device=device, dtype=dtype)
        return video_frames, audio, audio_latent

    def _write_video(self, path: pathlib.Path, frames, fps: int) -> None:
        height, width = frames[0].height, frames[0].width
        command = [
            self.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-pix_fmt",
            "gbrp",
            str(path),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        try:
            for frame in frames:
                process.stdin.write(np.asarray(frame.convert("RGB"), dtype=np.uint8).tobytes())
            process.stdin.close()
        finally:
            rc = process.wait()
        if rc != 0:
            raise RuntimeError(f"ffv1 encode failed (exit {rc}) for {path}")

    def _read_video(self, path: pathlib.Path, frames: int, canvas) -> list:
        from PIL import Image

        height, width = int(canvas[0]), int(canvas[1])
        command = [
            self.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        raw = subprocess.run(command, capture_output=True)
        if raw.returncode != 0:
            raise RuntimeError(
                f"could not read chunk0 cache video {path}: {raw.stderr.decode('utf-8', 'replace')[:400]}"
            )
        expected = frames * height * width * 3
        if len(raw.stdout) != expected:
            raise RuntimeError(
                f"chunk0 cache {path} decoded to {len(raw.stdout)} bytes, expected {expected} "
                f"({frames}x{height}x{width}x3); the entry does not match its key"
            )
        array = np.frombuffer(raw.stdout, np.uint8).reshape(frames, height, width, 3)
        return [Image.fromarray(frame) for frame in array]

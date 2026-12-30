"""Standard OpenAI-compatible VLM client for CineLong evaluation (Tracks 3 & 4).

Key design guarantees:
  - Reads credentials strictly from an environment variable (default
    ``OPENAI_API_KEY``); never auto-reads secret files from disk and redacts
    the API key from every error message.
  - Supports configurable video payload wire format (``image_url`` data URL by
    default for Gemini OpenAI-compatible gateways, or ``video_url``) plus a
    frame-sampling mode (``--frame-fps``) for image-only VLMs.
  - Fast-fails immediately (0 retries) on HTTP 400/401/403 (and other non-retryable
    4xx errors); retries with exponential backoff on 408/429/5xx and transport errors.
  - Mandatory media-delivery check verifying ``usage.prompt_tokens`` exceeds a
    conservative text-only lower bound, plus a synthetic probe
    (``probe_media_delivery`` / ``--check-media-delivery``) to catch gateways
    that silently drop ``video_url`` attachments.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .paths import ffmpeg_bin

MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

RETRYABLE_HTTP_CODES = {408, 429}
FAST_FAIL_HTTP_CODES = {400, 401, 403, 404, 422}


class VLMError(RuntimeError):
    """Error raised when a VLM gateway call fails."""

    def __init__(self, message: str, status_code: int = 0):
        super().__init__(message)
        self.status_code = status_code


class MediaDeliveryError(VLMError):
    """Raised when gateway token usage indicates media attachments were silently dropped."""


def encode_data_url(path: Path) -> str:
    path = Path(path)
    mime = MIME_BY_EXT.get(path.suffix.lower())
    if mime is None:
        raise ValueError(f"Unsupported media file extension: {path.suffix!r}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _make_solid_png_bytes(width: int = 64, height: int = 64, rgb: Tuple[int, int, int] = (0, 0, 0)) -> bytes:
    """Create a valid minimal RGB PNG in memory without external dependencies."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_row = b"\x00" + bytes(rgb) * width
    raw = raw_row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )


def _sample_video_frames(video_path: Path, frame_fps: float, max_width: int = 512) -> List[Tuple[float, Path]]:
    """Extract JPEG frames from ``video_path`` at ``frame_fps`` into a temporary directory."""
    if frame_fps <= 0:
        raise ValueError(f"frame_fps must be positive, got {frame_fps}")
    tmp_dir = Path(tempfile.mkdtemp(prefix="cinelong_vlm_frames_"))
    vf = f"fps={frame_fps:.6f},scale='min({max_width},iw)':-2"
    cmd = [
        ffmpeg_bin(),
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-q:v",
        "3",
        str(tmp_dir / "f_%04d.jpg"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ffmpeg frame sampling failed for {video_path}: {res.stderr.strip()[:300]}")
    files = sorted(tmp_dir.glob("f_*.jpg"))
    if not files:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ffmpeg frame sampling produced 0 frames for {video_path}")
    return [(i / frame_fps, f) for i, f in enumerate(files)]


def estimate_text_token_lower_bound(content: List[dict]) -> int:
    """Conservative lower bound on text-only prompt tokens across all text parts."""
    total_chars = 0
    for part in content:
        if part.get("type") == "text":
            total_chars += len(str(part.get("text") or ""))
    if total_chars == 0:
        return 0
    # English BPE averages ~4 chars/token; 5.5 chars/token gives a safe lower bound.
    return max(1, int(total_chars / 5.5))


def count_media_parts(content: List[dict]) -> int:
    return sum(1 for p in content if p.get("type") in {"image_url", "video_url", "input_audio"})


class VLMClient:
    """OpenAI-compatible multimodal chat-completions client with media-delivery verification."""

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        max_tokens_field: str = "max_tokens",
        timeout: float = 600.0,
        max_retries: int = 6,
        video_format: str = "image_url",
        frame_fps: Optional[float] = None,
        min_media_tokens: int = 64,
        verify_media_delivery: bool = True,
        backoff_base: float = 2.0,
        backoff_cap: float = 120.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        if video_format not in ("image_url", "video_url"):
            raise ValueError(f"video_format must be 'image_url' or 'video_url', got {video_format!r}")
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")

        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.environ.get("CINELONG_VLM_MODEL") or "gemini-3.1-pro-preview"
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_tokens_field = max_tokens_field
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.video_format = video_format
        self.frame_fps = float(frame_fps) if frame_fps is not None else None
        self.min_media_tokens = int(min_media_tokens)
        self.verify_media_delivery = bool(verify_media_delivery)
        self.backoff_base = float(backoff_base)
        self.backoff_cap = float(backoff_cap)
        self._sleep = sleep_fn
        self._opener = urllib.request.build_opener()

    def _get_api_key(self) -> str:
        """Read API key strictly from environment variable (never reads secret files)."""
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise VLMError(
                f"Environment variable {self.api_key_env!r} is not set. "
                f"Export {self.api_key_env} before invoking VLM evaluation."
            )
        return key

    def _redact(self, text: str, key: str) -> str:
        if key and key in text:
            return text.replace(key, "<REDACTED>")
        return text

    def build_image_part(self, image_path: Path) -> dict:
        return {"type": "image_url", "image_url": {"url": encode_data_url(image_path)}}

    def build_video_parts(self, video_path: Path) -> List[dict]:
        """Build OpenAI content parts for a video file using video_format or frame_fps sampling."""
        video_path = Path(video_path)
        if self.frame_fps is not None:
            sampled = _sample_video_frames(video_path, self.frame_fps)
            tmp_dir = sampled[0][1].parent
            try:
                parts: List[dict] = []
                for t_sec, img_path in sampled:
                    parts.append({"type": "text", "text": f"t={t_sec:.1f} s:"})
                    parts.append(self.build_image_part(img_path))
                return parts
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        url = encode_data_url(video_path)
        if self.video_format == "image_url":
            return [{"type": "image_url", "image_url": {"url": url}}]
        return [{"type": "video_url", "video_url": {"url": url}}]

    def verify_usage_media_delivery(self, content: List[dict], usage: Dict[str, object]) -> None:
        """Raise MediaDeliveryError if usage.prompt_tokens indicates media parts were dropped."""
        n_media = count_media_parts(content)
        if n_media == 0 or not self.verify_media_delivery:
            return
        prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is None:
            return
        try:
            prompt_tokens_int = int(prompt_tokens)
        except (TypeError, ValueError):
            return
        text_lb = estimate_text_token_lower_bound(content)
        required = text_lb + self.min_media_tokens
        if prompt_tokens_int < required:
            raise MediaDeliveryError(
                f"Silent media drop detected: usage.prompt_tokens={prompt_tokens_int} is below "
                f"text_lower_bound({text_lb}) + min_media_tokens({self.min_media_tokens}) = {required} "
                f"for {n_media} media attachment(s) (video_format={self.video_format!r}). "
                f"Try switching --video-format image_url or enabling --frame-fps."
            )

    def complete(
        self,
        content: List[dict],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> dict:
        """Send a single multimodal user message and return parsed response metadata."""
        api_key = self._get_api_key()
        temp = self.temperature if temperature is None else float(temperature)
        mtok = self.max_tokens if max_tokens is None else int(max_tokens)

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temp,
            self.max_tokens_field: mtok,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        endpoint = f"{self.base_url}/chat/completions"

        last_err: Optional[VLMError] = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
                with self._opener.open(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]
                text = choice.get("message", {}).get("content") or ""
                usage = dict(body.get("usage") or {})
                self.verify_usage_media_delivery(content, usage)
                return {
                    "text": text,
                    "finish_reason": choice.get("finish_reason"),
                    "usage": usage,
                    "model": body.get("model", self.model),
                    "latency_sec": round(time.time() - t0, 3),
                    "attempts": attempt,
                }
            except MediaDeliveryError:
                raise
            except urllib.error.HTTPError as err:
                raw_msg = err.read().decode("utf-8", errors="replace")[:500]
                msg = self._redact(f"HTTP {err.code}: {raw_msg}", api_key)
                last_err = VLMError(msg, status_code=err.code)
                if err.code in FAST_FAIL_HTTP_CODES or (400 <= err.code < 500 and err.code not in RETRYABLE_HTTP_CODES):
                    raise last_err
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                KeyError,
                IndexError,
                json.JSONDecodeError,
            ) as err:
                last_err = VLMError(self._redact(f"{type(err).__name__}: {err}", api_key))

            if attempt < self.max_retries:
                delay = min(self.backoff_cap, self.backoff_base * (2 ** (attempt - 1)))
                self._sleep(delay)

        assert last_err is not None
        raise last_err

    def probe_media_delivery(self, prefer_video: bool = True) -> dict:
        """Send a synthetic black frame/clip probe to verify the gateway delivers media tokens."""
        probe_prompt = "What is the dominant color of this media? Reply with one word."
        tmp_dir = Path(tempfile.mkdtemp(prefix="cinelong_media_probe_"))
        try:
            media_parts: List[dict]
            probe_kind = "image"
            if prefer_video and self.frame_fps is None and shutil.which(ffmpeg_bin()):
                clip = tmp_dir / "black_1s.mp4"
                res = subprocess.run(
                    [
                        ffmpeg_bin(),
                        "-nostdin",
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=128x128:d=1:r=6",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(clip),
                    ],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0 and clip.is_file() and clip.stat().st_size > 0:
                    media_parts = self.build_video_parts(clip)
                    probe_kind = f"video:{self.video_format}"
                else:
                    img = tmp_dir / "black.png"
                    img.write_bytes(_make_solid_png_bytes(64, 64, (0, 0, 0)))
                    media_parts = [self.build_image_part(img)]
            else:
                img = tmp_dir / "black.png"
                img.write_bytes(_make_solid_png_bytes(64, 64, (0, 0, 0)))
                media_parts = [self.build_image_part(img)]

            content = [{"type": "text", "text": probe_prompt}, *media_parts]
            res = self.complete(content, temperature=0.0, max_tokens=32)
            return {
                "ok": True,
                "probe_kind": probe_kind,
                "model": res["model"],
                "prompt_tokens": res["usage"].get("prompt_tokens"),
                "text_lower_bound": estimate_text_token_lower_bound(content),
                "min_media_tokens": self.min_media_tokens,
                "reply": res["text"][:100],
                "latency_sec": res["latency_sec"],
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def add_vlm_args(parser: argparse.ArgumentParser) -> None:
    """Register standard OpenAI-compatible VLM CLI flags on an ArgumentParser."""
    g = parser.add_argument_group("VLM judge settings")
    g.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: $OPENAI_BASE_URL)")
    g.add_argument("--model", default=None, help="Judge model name (default: $CINELONG_VLM_MODEL or gemini-3.1-pro-preview)")
    g.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key (default: OPENAI_API_KEY)")
    g.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    g.add_argument("--max-tokens", type=int, default=8192, help="Max completion tokens (default: 8192)")
    g.add_argument(
        "--max-tokens-field",
        default="max_tokens",
        choices=("max_tokens", "max_completion_tokens"),
        help="Request JSON key for token limit (default: max_tokens)",
    )
    g.add_argument("--timeout", type=float, default=600.0, help="HTTP request timeout in seconds (default: 600)")
    g.add_argument("--max-retries", type=int, default=6, help="Max attempts on retryable errors (default: 6)")
    g.add_argument(
        "--video-format",
        default="image_url",
        choices=("image_url", "video_url"),
        help="Wire format for MP4 data URLs (default: image_url)",
    )
    g.add_argument(
        "--frame-fps",
        type=float,
        default=None,
        help="If set, sample JPEG frames from video clips at this FPS for image-only VLMs",
    )
    g.add_argument(
        "--min-media-tokens",
        type=int,
        default=64,
        help="Minimum extra prompt_tokens required above text lower bound to confirm media delivery",
    )
    g.add_argument(
        "--check-media-delivery",
        action="store_true",
        help="Send a synthetic black media probe before evaluation to verify the gateway delivers media",
    )


def client_from_args(args: argparse.Namespace) -> VLMClient:
    return VLMClient(
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_tokens_field=args.max_tokens_field,
        timeout=args.timeout,
        max_retries=args.max_retries,
        video_format=args.video_format,
        frame_fps=args.frame_fps,
        min_media_tokens=args.min_media_tokens,
    )

#!/usr/bin/env python
"""Goal-Driven Memory Agent (GDMA) history router for CineLong inference.

Evaluates each candidate past chunk independently against the upcoming chunk's
prompt and the story context so far, returning a validated relevance verdict
and one chosen keyframe per detected shot. Chunks are then ranked in
deterministic arithmetic (``useful[:K] or ranked[:1]``, ties broken toward the
earlier chunk index).

Supports:
- Standard OpenAI-compatible HTTP chat/completions endpoints (default
  ``https://api.openai.com/v1`` or ``OPENAI_BASE_URL``, API key from
  ``OPENAI_API_KEY`` — never auto-reads secret files).
- Optional local VLM routing server (``--serve-local``, defaulting to
  ``--host 127.0.0.1``).
- 8-way concurrent chunk assessment with deterministic ascending chunk ordering.
- Immediate per-chunk disk persistence (``routing/step_XX/chunk_YY.json``) and
  strict SHA-256 request/config validation before reusing any persisted route.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCHEMA_VERSION = "omni-history-route-v2"

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ROUTER_MODEL = "gemini-3.1-pro-preview"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_LOCAL_HOST = "127.0.0.1"
DEFAULT_LOCAL_PORT = 8711
DEFAULT_TIMEOUT_SEC = 300.0
DEFAULT_MAX_RETRIES = 6
DEFAULT_RETRY_WAIT_SEC = 2.0
DEFAULT_MAX_RETRY_WAIT_SEC = 60.0
DEFAULT_PARALLEL = 8
MAX_EVIDENCE_IMAGES = 12
FALLBACK_NEW_TOKENS = 4096

BACKENDS = ("openai_api", "local_vlm")

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_INTEGER = re.compile(r"\s*-?\d+\s*")
_FAST_FAIL_HTTP_CODES = frozenset({400, 401, 403})
_RETRYABLE_HTTP_CODES = frozenset({408, 429})

# Exact GDMA paper prompt preserved verbatim.
INSTRUCTIONS = """\
You are the history router for a long-video generator.

The generator writes one chunk of audio-visual video at a time. Everything it has
already produced can serve as memory, but the memory bank holds at most
{max_memory_chunks} chunks, so the useful ones have to be identified. A remembered
chunk contributes exactly one frame per shot it contains, so you also decide which
frame of each shot represents it.

You are looking at exactly ONE past chunk: a set of still frames taken from it, and the
prompt it was generated from. You are also given the story so far in prompts and the
prompt of the chunk that is about to be generated. Judge only this one chunk, on its own
merits. You are not choosing between chunks and you do not know what the other chunks
contain; the scores you give will be compared across chunks afterwards.

First read the upcoming chunk's prompt and write down what it needs held visually
constant, in three kinds:

- CHARACTERS: who appears, and what has to stay the same about them -- face, hair,
  build, clothing, age.
- ENVIRONMENT: where it happens, and which part of that place has to match -- room,
  street, lighting, time of day, weather.
- OBJECTS: which props or vehicles or devices the action turns on, and what has to stay
  recognisable about them.

Then look at this chunk's frames and say, for each kind, what they actually show that
serves that need. Be concrete about visual quality, because a frame is only useful as
memory if the generator can copy from it:

- A character is served by an unambiguous, sharp face, and by a full-figure or
  upper-body view that fixes clothing and overall state. A blurred profile or the back
  of a head is not evidence of anyone.
- An environment is served by a frame whose angle and lighting match the part of the
  place the upcoming chunk needs, not merely by being the same location.
- An object is served by a frame where it is large enough and sharp enough to be
  redrawn.
- The prompt says what was requested; the frames show what was produced. When they
  disagree, trust the frames.
- A chunk whose appearance contradicts what the upcoming prompt says must change is a
  risk, not an asset.
- Being recent is not by itself a reason to score a chunk highly.

Answer with one JSON object and nothing else:

{{
  "schema_version": "{schema_version}",
  "chunk_id": {chunk_id},
  "target_needs": {{
    "characters": ["who or what has to stay consistent"],
    "environment": ["which part of the place has to match"],
    "objects": ["which props have to stay recognisable"]
  }},
  "evidence": {{
    "characters": [{{"image": 1, "note": "what this frame establishes, and how clearly"}}],
    "environment": [{{"image": 2, "note": "..."}}],
    "objects": [{{"image": 3, "note": "..."}}]
  }},
  "risks": ["what in this chunk could mislead the upcoming chunk"],
  "useful": true,
  "relevance_score": 0.0,
  "keyframe_per_shot": [{keyframe_example}]
}}

`relevance_score` is between 0.0 and 1.0: 0.0 means this chunk offers the upcoming
chunk nothing, 1.0 means it is the single best possible reference for it. Set `useful`
to false when the chunk should not be remembered at all.

`keyframe_per_shot` must contain exactly one entry for every shot of this chunk -- shots
{shot_ids} -- even if you set `useful` to false. `frame` must be one of the frame numbers
offered for that shot, listed with the images below. Prefer the frame that covers the
most of the needs above and is the sharpest; an `image` number in `evidence` refers to
the labels below, while `frame` is the frame number.
"""


# -- exceptions ----------------------------------------------------------------


class RouteFormatError(ValueError):
    """The response could not be read as this schema at all."""


class RouteRejected(ValueError):
    """The response parsed, or persisted artifact failed validation, and must not run."""


class RouterCallError(RuntimeError):
    """A transient transport or server error that may be retried."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        is_timeout: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.is_timeout = is_timeout


class RouterFatalError(RuntimeError):
    """A non-retryable routing failure (auth/client error, invalid output, or exhausted retries)."""


# -- schema dataclasses --------------------------------------------------------


@dataclass(frozen=True)
class TargetBrief:
    """The chunk about to be generated."""

    chunk_id: int
    prompt: str
    start_sec: float
    frames: int


@dataclass(frozen=True)
class StoryBeat:
    """One finished chunk's prompt caption for text-only story context."""

    chunk_id: int
    start_sec: float
    end_sec: float
    caption: str


@dataclass(frozen=True)
class CandidateRef:
    """One candidate still frame offered to the router."""

    shot: int
    frame: int
    sec_in_chunk: float
    path: str
    sha256: str

    def record(self) -> dict:
        return {
            "shot": self.shot,
            "frame": self.frame,
            "sec_in_chunk": round(self.sec_in_chunk, 3),
            "path": self.path,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class HistoryChunkCard:
    """One generated history chunk and its candidate frames."""

    chunk_id: int
    start_sec: float
    end_sec: float
    caption: str
    detected_shot_count: int
    candidates: tuple[CandidateRef, ...] = ()

    @property
    def shot_ids(self) -> tuple[int, ...]:
        return tuple(sorted({candidate.shot for candidate in self.candidates}))

    def frames_in_shot(self, shot: int) -> tuple[int, ...]:
        return tuple(sorted(c.frame for c in self.candidates if c.shot == shot))

    def record(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "detected_shot_count": self.detected_shot_count,
            "caption": self.caption,
            "candidates": [candidate.record() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class HistoryRoutingRequest:
    """One complete routing question for a target chunk."""

    target: TargetBrief
    history: tuple[HistoryChunkCard, ...]
    max_memory_chunks: int
    story_context: tuple[StoryBeat, ...] = ()

    @property
    def candidate_ids(self) -> tuple[int, ...]:
        return tuple(card.chunk_id for card in self.history)

    def card(self, chunk_id: int) -> HistoryChunkCard:
        for card in self.history:
            if card.chunk_id == chunk_id:
                return card
        raise RouteRejected(f"chunk {chunk_id} is not part of this request's history")

    def record(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "target": {
                "chunk_id": self.target.chunk_id,
                "start_sec": round(self.target.start_sec, 3),
                "frames": self.target.frames,
                "prompt": self.target.prompt,
            },
            "max_memory_chunks": self.max_memory_chunks,
            "story_context": [
                {
                    "chunk_id": beat.chunk_id,
                    "start_sec": round(beat.start_sec, 3),
                    "end_sec": round(beat.end_sec, 3),
                    "caption": beat.caption,
                }
                for beat in self.story_context
            ],
            "history": [card.record() for card in self.history],
        }


@dataclass(frozen=True)
class ChunkAssessment:
    """Per-chunk GDMA verdict and per-shot keyframe picks."""

    chunk_id: int
    useful: bool
    relevance: float
    keyframes: tuple[tuple[int, int], ...] = ()
    payload: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "useful": self.useful,
            "relevance": self.relevance,
            "keyframe_per_shot": [
                {"shot": shot, "frame": frame} for shot, frame in self.keyframes
            ],
            "model_payload": self.payload,
        }


@dataclass(frozen=True)
class HistoryRoute:
    """Validated routing plan with ascending ``selected_chunk_ids``."""

    target_chunk_id: int
    selected_chunk_ids: tuple[int, ...]
    keyframes: dict = field(default_factory=dict)
    payload: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "target_chunk_id": self.target_chunk_id,
            "selected_chunk_ids": list(self.selected_chunk_ids),
            "keyframe_per_shot": {
                str(chunk_id): [{"shot": shot, "frame": frame} for shot, frame in pairs]
                for chunk_id, pairs in sorted(self.keyframes.items())
            },
            "model_payload": self.payload,
        }


@dataclass(frozen=True)
class ImageEvidence:
    """Verified still-frame attachments for one history chunk."""

    chunk_id: int
    images: tuple[dict, ...]

    @property
    def bytes(self) -> int:
        return sum(entry["bytes"] for entry in self.images)

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        for entry in self.images:
            digest.update(entry["sha256"].encode("ascii"))
        return digest.hexdigest()

    def record(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "images": list(self.images),
            "image_count": len(self.images),
            "bytes": self.bytes,
            "sha256": self.sha256,
            "modality": "still_frames",
            "audio_track": "none",
        }


@dataclass
class BackendAnswer:
    """One completed VLM response before schema parsing."""

    text: str
    model: str
    finish_reason: str | None
    usage: dict = field(default_factory=dict)
    latency_sec: float = 0.0


# -- hashing & atomic JSON persistence -----------------------------------------


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(obj: dict) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _atomic_write_text(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def image_evidence(chunk_id: int, candidates) -> ImageEvidence:
    """Verify candidate JPEG files on disk and compute their aggregate digest."""
    images = []
    for candidate in candidates:
        path = pathlib.Path(candidate.path)
        if not path.exists():
            raise FileNotFoundError(
                f"chunk {chunk_id} shot {candidate.shot}: candidate frame missing at {path}"
            )
        digest = sha256_of(path)
        if candidate.sha256 and digest != candidate.sha256:
            raise RuntimeError(
                f"{path}: candidate frame changed since selection "
                f"({candidate.sha256[:12]} -> {digest[:12]})"
            )
        images.append(
            {
                "shot": candidate.shot,
                "frame": candidate.frame,
                "sec_in_chunk": round(candidate.sec_in_chunk, 3),
                "path": str(path),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
    if not images:
        raise ValueError(f"chunk {chunk_id} has no candidate frames to show the router")
    return ImageEvidence(chunk_id=chunk_id, images=tuple(images))


# -- parsing, validation & ranking ---------------------------------------------


def extract_json_object(text: str) -> dict:
    """Extract the single JSON object from a model answer using brace counting."""
    if not isinstance(text, str) or not text.strip():
        raise RouteFormatError("empty response")
    stripped = _FENCE.sub("", text.strip())
    start = stripped.find("{")
    if start < 0:
        raise RouteFormatError(f"no JSON object in response: {stripped[:200]!r}")
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(stripped)):
        character = stripped[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                block = stripped[start : index + 1]
                try:
                    payload = json.loads(block)
                except json.JSONDecodeError as error:
                    raise RouteFormatError(f"response is not valid JSON: {error}") from error
                if not isinstance(payload, dict):
                    raise RouteFormatError(
                        f"response JSON is {type(payload).__name__}, not an object"
                    )
                return payload
    raise RouteFormatError("response has an unterminated JSON object (likely truncated)")


def _as_int(value, *, what: str) -> int:
    if isinstance(value, bool):
        raise RouteFormatError(f"{what} is a boolean: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _INTEGER.fullmatch(value):
        return int(value)
    raise RouteFormatError(f"{what} is not an integer: {value!r}")


def _chunk_ids(raw) -> list[int]:
    if not isinstance(raw, list):
        raise RouteFormatError(f"selected_chunk_ids is {type(raw).__name__}, not a list")
    return [_as_int(entry, what="selected_chunk_ids entry") for entry in raw]


def parse_keyframe_plan(raw, card: HistoryChunkCard) -> tuple[tuple[int, int], ...]:
    """Validate and return ``((shot, frame), ...)`` ascending by shot."""
    shots = card.shot_ids
    if not shots:
        raise RouteRejected(f"chunk {card.chunk_id} has no candidate frames to choose from")
    if not isinstance(raw, list):
        raise RouteFormatError(
            f"chunk {card.chunk_id}: keyframe_per_shot is {type(raw).__name__}, not a list"
        )
    picks: dict[int, int] = {}
    for entry in raw:
        if isinstance(entry, dict):
            if "shot" not in entry or "frame" not in entry:
                raise RouteFormatError(
                    f"chunk {card.chunk_id}: a keyframe_per_shot entry lacks shot or frame: {entry!r}"
                )
            shot = _as_int(entry["shot"], what=f"chunk {card.chunk_id} shot")
            frame = _as_int(entry["frame"], what=f"chunk {card.chunk_id} frame")
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            shot = _as_int(entry[0], what=f"chunk {card.chunk_id} shot")
            frame = _as_int(entry[1], what=f"chunk {card.chunk_id} frame")
        else:
            raise RouteFormatError(
                f"chunk {card.chunk_id}: unreadable keyframe_per_shot entry: {entry!r}"
            )
        if shot in picks:
            raise RouteRejected(f"chunk {card.chunk_id}: shot {shot} was chosen twice")
        if shot not in shots:
            raise RouteRejected(
                f"chunk {card.chunk_id}: shot {shot} is not one of its shots {list(shots)}"
            )
        offered = card.frames_in_shot(shot)
        if frame not in offered:
            raise RouteRejected(
                f"chunk {card.chunk_id} shot {shot}: frame {frame} was never offered; "
                f"the candidates were {list(offered)}"
            )
        picks[shot] = frame
    missing = [shot for shot in shots if shot not in picks]
    if missing:
        raise RouteRejected(
            f"chunk {card.chunk_id}: shots {missing} were left without a keyframe, and the "
            f"memory bank has a slot for each"
        )
    return tuple((shot, picks[shot]) for shot in shots)


def parse_assessment(text: str, card: HistoryChunkCard) -> ChunkAssessment:
    """Parse and validate one history chunk's GDMA JSON response."""
    payload = extract_json_object(text)
    for field_name in ("useful", "relevance_score", "keyframe_per_shot"):
        if field_name not in payload:
            raise RouteFormatError(
                f"chunk {card.chunk_id}: assessment has no {field_name}: {sorted(payload)!r}"
            )
    useful = payload["useful"]
    if isinstance(useful, str) and useful.strip().lower() in ("true", "false"):
        useful = useful.strip().lower() == "true"
    if not isinstance(useful, bool):
        raise RouteFormatError(f"chunk {card.chunk_id}: useful is not a boolean: {useful!r}")
    relevance = payload["relevance_score"]
    if isinstance(relevance, str):
        try:
            relevance = float(relevance)
        except ValueError as error:
            raise RouteFormatError(
                f"chunk {card.chunk_id}: relevance_score is not a number: {relevance!r}"
            ) from error
    if isinstance(relevance, bool) or not isinstance(relevance, (int, float)):
        raise RouteFormatError(
            f"chunk {card.chunk_id}: relevance_score is not a number: {relevance!r}"
        )
    if not 0.0 <= float(relevance) <= 1.0:
        raise RouteRejected(f"chunk {card.chunk_id}: relevance_score {relevance} is outside 0..1")
    claimed = payload.get("chunk_id")
    if claimed is not None and _as_int(claimed, what="chunk_id") != card.chunk_id:
        raise RouteRejected(
            f"assessment answers chunk {claimed}, was asked about {card.chunk_id}"
        )
    keyframes = parse_keyframe_plan(payload["keyframe_per_shot"], card)
    payload["chunk_id"] = card.chunk_id
    return ChunkAssessment(
        chunk_id=card.chunk_id,
        useful=bool(useful),
        relevance=float(relevance),
        keyframes=keyframes,
        payload=payload,
    )


def route_from_assessments(assessments, request: HistoryRoutingRequest) -> HistoryRoute:
    """Rank per-chunk verdicts into a validated ``HistoryRoute``.

    - Below capacity (``len(history) <= K``): all chunks are selected while still
      honoring every chunk's GDMA keyframe picks.
    - Above capacity: ``useful[:K] or ranked[:1]``, sorted by ``(-relevance, chunk_id)``
      so ties break toward the earlier chunk index (no recency bias).
    """
    judged = {assessment.chunk_id: assessment for assessment in assessments}
    missing = [card.chunk_id for card in request.history if card.chunk_id not in judged]
    if missing:
        raise RouteRejected(
            f"target {request.target.chunk_id}: chunks {missing} were never judged"
        )

    ranked = sorted(judged.values(), key=lambda a: (-a.relevance, a.chunk_id))
    useful = [a for a in ranked if a.useful]
    forced = len(judged) <= request.max_memory_chunks
    if forced:
        chosen = sorted(judged.values(), key=lambda a: a.chunk_id)
    else:
        chosen = useful[: request.max_memory_chunks] or ranked[:1]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": "per_chunk_keyframes",
        "target_chunk_id": request.target.chunk_id,
        "forced_selection": forced,
        "no_chunk_marked_useful": not useful,
        "assessments": [a.record() for a in sorted(judged.values(), key=lambda a: a.chunk_id)],
        "ranking": [
            {"chunk_id": a.chunk_id, "relevance": a.relevance, "useful": a.useful}
            for a in ranked
        ],
    }
    return validate_route(
        {
            "target_chunk_id": request.target.chunk_id,
            "selected_chunk_ids": [a.chunk_id for a in chosen],
            "keyframe_per_shot": {a.chunk_id: a.keyframes for a in chosen},
            **payload,
        },
        request,
    )


def _keyframes_for(payload, request: HistoryRoutingRequest, selected) -> dict:
    raw = payload.get("keyframe_per_shot") or {}
    if not isinstance(raw, dict):
        raise RouteFormatError(f"keyframe_per_shot is {type(raw).__name__}, not an object")
    by_chunk = {_as_int(key, what="keyframe_per_shot key"): value for key, value in raw.items()}
    unexpected = sorted(set(by_chunk) - set(selected))
    if unexpected:
        raise RouteRejected(f"keyframe_per_shot names unselected chunks: {unexpected}")
    keyframes = {}
    for chunk_id in selected:
        if chunk_id not in by_chunk:
            raise RouteRejected(
                f"chunk {chunk_id} is in the bank but has no keyframe_per_shot; every "
                f"remembered chunk contributes one frame per shot"
            )
        entries = by_chunk[chunk_id]
        if isinstance(entries, tuple):
            entries = list(entries)
        keyframes[chunk_id] = parse_keyframe_plan(entries, request.card(chunk_id))
    return keyframes


def validate_route(payload: dict, request: HistoryRoutingRequest) -> HistoryRoute:
    """Validate all invariants of a routing plan and return it sorted chronologically."""
    selected = _chunk_ids(payload["selected_chunk_ids"])
    candidates = request.candidate_ids
    capacity = request.max_memory_chunks
    target_id = request.target.chunk_id

    claimed = payload.get("target_chunk_id")
    if claimed is not None and _as_int(claimed, what="target_chunk_id") != target_id:
        raise RouteRejected(
            f"route answers target {claimed}, the rollout asked about {target_id}"
        )
    if not candidates:
        raise RouteRejected("routing was called with no ready history")
    if not selected:
        raise RouteRejected(
            f"target {target_id} has {len(candidates)} ready history chunks but the route "
            f"selected none"
        )
    if len(selected) > capacity:
        raise RouteRejected(
            f"route selected {len(selected)} chunks, the bank holds {capacity}"
        )
    if len(set(selected)) != len(selected):
        raise RouteRejected(f"route repeats a chunk id: {selected}")
    unknown = [i for i in selected if i not in set(candidates)]
    if unknown:
        raise RouteRejected(f"route names chunks that are not ready history: {unknown}")
    ahead = [i for i in selected if i >= target_id]
    if ahead:
        raise RouteRejected(f"route names the target or the future: {ahead}")
    ordered = sorted(selected)
    return HistoryRoute(
        target_chunk_id=target_id,
        selected_chunk_ids=tuple(ordered),
        keyframes=_keyframes_for(payload, request, ordered),
        payload=payload,
    )


# -- prompt construction -------------------------------------------------------


def image_label(position: int, image: dict) -> str:
    """Label one attached still frame identically across all backends."""
    return (
        f"Image {position}: shot {image['shot']}, frame {image['frame']}, "
        f"t={image['sec_in_chunk']:.2f}s into this chunk"
    )


def build_prompt(request: HistoryRoutingRequest, card: HistoryChunkCard, images) -> str:
    """Build the exact GDMA prompt for evaluating one history chunk."""
    shot_ids = card.shot_ids
    example = ", ".join(
        '{"shot": %d, "frame": %d}' % (shot, card.frames_in_shot(shot)[0])
        for shot in shot_ids
    )
    header = INSTRUCTIONS.format(
        max_memory_chunks=request.max_memory_chunks,
        schema_version=SCHEMA_VERSION,
        chunk_id=card.chunk_id,
        shot_ids=list(shot_ids),
        keyframe_example=example,
    )
    story = "\n".join(
        f"- chunk {beat.chunk_id} ({beat.start_sec:.1f}s-{beat.end_sec:.1f}s): {beat.caption}"
        for beat in request.story_context
    )
    offered = "\n".join(
        f"- shot {shot}: frames {list(card.frames_in_shot(shot))}" for shot in shot_ids
    )
    listing = "\n".join(
        image_label(position, image) for position, image in enumerate(images, start=1)
    )
    return (
        f"{header}\n"
        f"## The story so far, in the prompts it was generated from\n\n{story}\n\n"
        f"## The attached frames are history chunk {card.chunk_id}\n\n"
        f"It runs {card.start_sec:.3f}s - {card.end_sec:.3f}s of the story and contains "
        f"{len(shot_ids)} shots. It was generated from this prompt:\n\n{card.caption}\n\n"
        f"Frames offered, by shot:\n{offered}\n\n"
        f"Attached, in order:\n{listing}\n\n"
        f"## The chunk about to be generated (chunk {request.target.chunk_id}, "
        f"{request.target.frames} frames, starting at {request.target.start_sec:.3f}s)\n\n"
        f"{request.target.prompt}\n\n"
        f"## Answer\n\nJudge chunk {card.chunk_id} only, and choose one frame for each of "
        f"its shots {list(shot_ids)}. JSON only."
    )


# -- HTTP transport & backends -------------------------------------------------


def _is_timeout_error(error: BaseException) -> bool:
    if isinstance(error, (TimeoutError, socket.timeout)):
        return True
    if isinstance(error, urllib.error.URLError) and isinstance(
        error.reason, (TimeoutError, socket.timeout)
    ):
        return True
    return "timed out" in str(error).lower()


def _post_json(url: str, payload: dict, *, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    for name, value in headers.items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        if error.code in _FAST_FAIL_HTTP_CODES or (
            400 <= error.code < 500 and error.code not in _RETRYABLE_HTTP_CODES
        ):
            raise RouterFatalError(f"HTTP {error.code} from {url}: {detail}") from error
        raise RouterCallError(
            f"HTTP {error.code} from {url}: {detail}",
            status_code=error.code,
            is_timeout=(error.code == 408),
        ) from error
    except (urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError, OSError) as error:
        raise RouterCallError(
            f"call to {url} failed: {type(error).__name__}: {error}",
            is_timeout=_is_timeout_error(error),
        ) from error


def _get_json(url: str, *, headers: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, method="GET")
    for name, value in headers.items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        if error.code in _FAST_FAIL_HTTP_CODES or (
            400 <= error.code < 500 and error.code not in _RETRYABLE_HTTP_CODES
        ):
            raise RouterFatalError(f"HTTP {error.code} from {url}: {detail}") from error
        raise RouterCallError(
            f"HTTP {error.code} from {url}: {detail}",
            status_code=error.code,
            is_timeout=(error.code == 408),
        ) from error
    except (urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError, OSError) as error:
        raise RouterCallError(
            f"call to {url} failed: {type(error).__name__}: {error}",
            is_timeout=_is_timeout_error(error),
        ) from error


class OpenAICompatibleRoutingBackend:
    """Standard OpenAI-compatible multimodal chat/completions routing backend."""

    name = "openai_api"

    def __init__(
        self,
        *,
        model: str = DEFAULT_ROUTER_MODEL,
        base_url: str | None = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        temperature: float | None = None,
        max_images: int = MAX_EVIDENCE_IMAGES,
    ):
        resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        self.model = model
        self.base_url = resolved_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = float(timeout)
        self.temperature = None if temperature is None else float(temperature)
        self.max_images = int(max_images)

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "temperature": self.temperature,
            "timeout_sec": self.timeout,
            "max_output_tokens": None,
            "max_images": self.max_images,
        }

    def config_identity(self) -> dict:
        """Stable config fields that must match when resuming a persisted route."""
        return {
            "backend": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_images": self.max_images,
        }

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RouterFatalError(
                f"{self.api_key_env} is not set; export it in your environment before "
                f"running GDMA routing"
            )
        return key

    def answer(self, prompt: str, images, *, drop_temperature: bool = False) -> BackendAnswer:
        authorization = f"Bearer {self._api_key()}"
        images = list(images)
        if len(images) > self.max_images:
            raise RouterFatalError(
                f"{len(images)} candidate frames exceed this backend's {self.max_images}-image "
                f"limit; lower --candidate-max-per-chunk rather than sending a truncated set"
            )
        content = []
        for position, image in enumerate(images, start=1):
            payload = base64.b64encode(pathlib.Path(image["path"]).read_bytes()).decode("ascii")
            content.append({"type": "text", "text": image_label(position, image)})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{payload}"},
                }
            )
        content.append({"type": "text", "text": prompt})
        body: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
        }
        if self.temperature is not None and not drop_temperature:
            body["temperature"] = self.temperature

        started = time.time()
        response = _post_json(
            f"{self.base_url}/chat/completions",
            body,
            headers={"Authorization": authorization},
            timeout=self.timeout,
        )
        latency = time.time() - started
        try:
            choice = response["choices"][0]
        except (KeyError, IndexError, TypeError) as error:
            raise RouterCallError(f"response has no choices: {str(response)[:300]}") from error
        usage = dict(response.get("usage") or {})
        usage["image_count"] = len(images)
        return BackendAnswer(
            text=choice.get("message", {}).get("content") or "",
            model=response.get("model", self.model),
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            latency_sec=latency,
        )


class LocalQwenRoutingBackend:
    """Client for a resident local Qwen-VL HTTP routing server (POST /route)."""

    name = "local_vlm"

    def __init__(
        self,
        *,
        url: str,
        model_name: str | None = None,
        server_fingerprint: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        temperature: float | None = None,
        max_images: int = MAX_EVIDENCE_IMAGES,
    ):
        self.url = url.rstrip("/")
        self._explicit_model = model_name
        self.model = model_name or DEFAULT_LOCAL_MODEL
        self.server_fingerprint: str | None = server_fingerprint
        self.server_model_path: str | None = None
        self.timeout = float(timeout)
        self.temperature = None if temperature is None else float(temperature)
        self.max_images = int(max_images)

    def probe_health(self, *, timeout: float = 15.0) -> dict:
        """Query ``GET /health`` and lock the resident server's model fingerprint."""
        info = _get_json(f"{self.url}/health", headers={}, timeout=min(self.timeout, timeout))
        fp = info.get("fingerprint")
        if fp:
            self.server_fingerprint = str(fp)
            if self._explicit_model is None:
                self.model = f"local_vlm:{self.server_fingerprint}"
        if info.get("model_path"):
            self.server_model_path = str(info["model_path"])
        return info

    def _try_refresh_identity(self) -> None:
        if self.server_fingerprint is not None:
            return
        try:
            self.probe_health(timeout=2.0)
        except (RouterCallError, RouterFatalError):
            pass

    def describe(self) -> dict:
        self._try_refresh_identity()
        return {
            "backend": self.name,
            "model": self.model,
            "url": self.url,
            "server_fingerprint": self.server_fingerprint,
            "server_model_path": self.server_model_path,
            "temperature": self.temperature,
            "timeout_sec": self.timeout,
            "max_output_tokens": "remaining_context",
            "max_images": self.max_images,
        }

    def config_identity(self) -> dict:
        self._try_refresh_identity()
        return {
            "backend": self.name,
            "model": self.model,
            "url": self.url,
            "server_fingerprint": self.server_fingerprint,
            "server_model_path": self.server_model_path,
            "temperature": self.temperature,
            "max_images": self.max_images,
        }

    def answer(self, prompt: str, images, *, drop_temperature: bool = False) -> BackendAnswer:
        images = list(images)
        if len(images) > self.max_images:
            raise RouterFatalError(
                f"{len(images)} candidate frames exceed this backend's {self.max_images}-image "
                f"limit; lower --candidate-max-per-chunk rather than sending a truncated set"
            )
        payload: dict = {
            "prompt": prompt,
            "image_paths": [image["path"] for image in images],
            "image_labels": [
                image_label(position, image) for position, image in enumerate(images, start=1)
            ],
        }
        if self.temperature is not None and not drop_temperature:
            payload["temperature"] = self.temperature
        started = time.time()
        response = _post_json(
            f"{self.url}/route",
            payload,
            headers={},
            timeout=self.timeout,
        )
        if "error" in response:
            raise RouterCallError(f"local router server reported: {response['error']}")
        resp_model = response.get("model") or self.model
        if isinstance(resp_model, str) and resp_model.startswith("local_vlm:") and self.server_fingerprint is None:
            self.server_fingerprint = resp_model[len("local_vlm:") :]
        return BackendAnswer(
            text=response.get("text") or "",
            model=resp_model,
            finish_reason=response.get("finish_reason"),
            usage=response.get("usage") or {},
            latency_sec=time.time() - started,
        )


def make_backend(
    name: str = "openai_api",
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    local_router_url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    temperature: float | None = None,
    max_images: int = MAX_EVIDENCE_IMAGES,
):
    if name == "openai_api":
        return OpenAICompatibleRoutingBackend(
            model=model or DEFAULT_ROUTER_MODEL,
            base_url=base_url,
            api_key_env=api_key_env,
            timeout=timeout,
            temperature=temperature,
            max_images=max_images,
        )
    if name == "local_vlm":
        if not local_router_url:
            raise ValueError("--router-backend local_vlm requires --local-router-url")
        return LocalQwenRoutingBackend(
            url=local_router_url,
            model_name=model,
            timeout=timeout,
            temperature=temperature,
            max_images=max_images,
        )
    raise ValueError(f"unknown router backend {name!r}, expected one of {BACKENDS}")


# -- GDMA agent with parallel assessment & per-call persistence ----------------


def backend_config_identity(backend, *, empty_retry: int = 0, timeout_drop_temperature: bool = False) -> dict:
    if hasattr(backend, "config_identity"):
        base = dict(backend.config_identity())
    else:
        desc = backend.describe()
        base = {
            "backend": desc.get("backend"),
            "model": desc.get("model"),
            "base_url": desc.get("base_url") or desc.get("url"),
            "temperature": desc.get("temperature"),
            "max_images": desc.get("max_images"),
        }
    base["empty_retry"] = int(empty_retry)
    base["timeout_drop_temperature"] = bool(timeout_drop_temperature)
    return base


class GDMARoutingAgent:
    """Backend-agnostic GDMA router with parallel assessment and per-call persistence."""

    def __init__(
        self,
        backend,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_wait_sec: float = DEFAULT_RETRY_WAIT_SEC,
        max_retry_wait_sec: float = DEFAULT_MAX_RETRY_WAIT_SEC,
        parallel: int = DEFAULT_PARALLEL,
        empty_retry: int = 0,
        timeout_drop_temperature: bool = False,
    ):
        self.backend = backend
        self.max_retries = max(0, int(max_retries))
        self.retry_wait_sec = max(0.0, float(retry_wait_sec))
        self.max_retry_wait_sec = max(0.0, float(max_retry_wait_sec))
        self.parallel = max(1, int(parallel))
        self.empty_retry = max(0, int(empty_retry))
        self.timeout_drop_temperature = bool(timeout_drop_temperature)

    def config_identity(self) -> dict:
        return backend_config_identity(
            self.backend,
            empty_retry=self.empty_retry,
            timeout_drop_temperature=self.timeout_drop_temperature,
        )

    def _backoff_wait(self, attempt_index: int) -> None:
        if self.retry_wait_sec <= 0.0:
            return
        delay = min(self.retry_wait_sec * (2 ** attempt_index), self.max_retry_wait_sec)
        time.sleep(delay)

    def _call_backend(self, prompt: str, images, *, drop_temperature: bool) -> BackendAnswer:
        if drop_temperature:
            return self.backend.answer(prompt, images, drop_temperature=True)
        return self.backend.answer(prompt, images)

    def _ask(self, prompt: str, images, *, about: str) -> tuple[BackendAnswer, list[dict], dict]:
        """Run one chunk call with exponential backoff, fast-fail on 400/401/403, and honest flags."""
        attempts: list[dict] = []
        network_retries_used = 0
        empty_retries_used = 0
        drop_temperature = False
        dropped_temperature_used = False

        while True:
            attempt_no = len(attempts) + 1
            try:
                answer = self._call_backend(prompt, images, drop_temperature=drop_temperature)
            except RouterFatalError:
                raise
            except RouterCallError as error:
                entry = {
                    "attempt": attempt_no,
                    "error": str(error)[:400],
                    "status_code": error.status_code,
                    "is_timeout": error.is_timeout,
                    "temperature_dropped": drop_temperature,
                }
                attempts.append(entry)
                if network_retries_used >= self.max_retries:
                    raise RouterFatalError(
                        f"{self.backend.name} failed after {len(attempts)} attempts for "
                        f"{about}; ending the case rather than falling back: {error}"
                    ) from error
                if (
                    error.is_timeout
                    and self.timeout_drop_temperature
                    and getattr(self.backend, "temperature", None) is not None
                    and not drop_temperature
                ):
                    drop_temperature = True
                    dropped_temperature_used = True
                self._backoff_wait(network_retries_used)
                network_retries_used += 1
                continue

            entry = {
                "attempt": attempt_no,
                "latency_sec": round(answer.latency_sec, 2),
                "finish_reason": answer.finish_reason,
                "usage": answer.usage,
                "temperature_dropped": drop_temperature,
            }
            attempts.append(entry)

            if answer.finish_reason == "length" or not answer.text.strip():
                if empty_retries_used < self.empty_retry:
                    self._backoff_wait(empty_retries_used)
                    empty_retries_used += 1
                    continue
                raise RouterFatalError(
                    f"{self.backend.name} returned no usable text for {about} "
                    f"(finish_reason={answer.finish_reason}, usage={answer.usage}); ending the case"
                )
            flags_report = {
                "empty_retries_used": empty_retries_used,
                "timeout_dropped_temperature": dropped_temperature_used,
            }
            return answer, attempts, flags_report

    def _try_load_chunk_cache(
        self,
        persist_dir: pathlib.Path | None,
        card: HistoryChunkCard,
        prompt: str,
        evidence: ImageEvidence,
        config_sha: str,
    ):
        if persist_dir is None:
            return None
        path = persist_dir / f"chunk_{card.chunk_id:02d}.json"
        if not path.is_file():
            return None
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if (
            stored.get("prompt_sha256") != prompt_sha
            or stored.get("evidence_sha256") != evidence.sha256
            or stored.get("backend_config_sha256") != config_sha
        ):
            return None
        raw_text = stored.get("raw_text")
        if not isinstance(raw_text, str):
            return None
        try:
            assessment = parse_assessment(raw_text, card)
        except (RouteFormatError, RouteRejected):
            return None
        meta = dict(stored.get("meta") or {})
        meta["reused_chunk_cache"] = True
        return {
            "chunk_id": card.chunk_id,
            "assessment": assessment,
            "meta": meta,
            "prompt": prompt,
            "raw_text": raw_text,
            "evidence": evidence,
        }

    def _persist_chunk_result(
        self,
        persist_dir: pathlib.Path | None,
        call: dict,
        *,
        config_sha: str,
    ) -> None:
        if persist_dir is None:
            return
        stem = f"chunk_{call['chunk_id']:02d}"
        meta = dict(call["meta"])
        chunk_payload = {
            "schema_version": SCHEMA_VERSION,
            "chunk_id": call["chunk_id"],
            "target_chunk_id": meta.get("target_chunk_id"),
            "prompt_sha256": meta["prompt_sha256"],
            "evidence_sha256": meta["evidence_sha256"],
            "backend_config_sha256": config_sha,
            "prompt": call["prompt"],
            "raw_text": call["raw_text"],
            "assessment": call["assessment"].record(),
            "evidence": call["evidence"].record(),
            "meta": meta,
        }
        _atomic_write_text(
            persist_dir / f"{stem}.json",
            json.dumps(chunk_payload, indent=2, ensure_ascii=False) + "\n",
        )
        _atomic_write_text(persist_dir / f"{stem}_prompt.txt", call["prompt"])
        _atomic_write_text(persist_dir / f"{stem}_raw_response.txt", call["raw_text"])
        meta_with_evidence = dict(meta)
        meta_with_evidence["evidence"] = call["evidence"].record()
        _atomic_write_text(
            persist_dir / f"{stem}_call_meta.json",
            json.dumps(meta_with_evidence, indent=2, ensure_ascii=False) + "\n",
        )

    def assess(
        self,
        request: HistoryRoutingRequest,
        card: HistoryChunkCard,
        evidence: ImageEvidence,
        *,
        persist_dir: pathlib.Path | None = None,
        config_sha: str | None = None,
    ) -> dict:
        """Assess one history chunk, optionally reusing/persisting ``chunk_YY.json``."""
        images = list(evidence.images)
        prompt = build_prompt(request, card, images)
        resolved_cfg_sha = config_sha or canonical_json_sha256(self.config_identity())

        cached = self._try_load_chunk_cache(
            persist_dir, card, prompt, evidence, resolved_cfg_sha
        )
        if cached is not None:
            return cached

        about = f"chunk {card.chunk_id} against target {request.target.chunk_id}"
        answer, attempts, flags_report = self._ask(prompt, images, about=about)
        meta = {
            **self.backend.describe(),
            "schema_version": SCHEMA_VERSION,
            "target_chunk_id": request.target.chunk_id,
            "chunk_id": card.chunk_id,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "evidence_sha256": evidence.sha256,
            "evidence_bytes": evidence.bytes,
            "image_count": len(images),
            "model": answer.model,
            "attempts": attempts,
            "empty_retries_used": flags_report["empty_retries_used"],
            "timeout_dropped_temperature": flags_report["timeout_dropped_temperature"],
            "backend_config_sha256": resolved_cfg_sha,
        }
        try:
            assessment = parse_assessment(answer.text, card)
        except (RouteFormatError, RouteRejected) as error:
            meta["validation"] = type(error).__name__
            raise RouterFatalError(
                f"{self.backend.name} produced an unusable assessment for {about}: {error}"
            ) from error
        meta["validation"] = "ok"
        meta["useful"] = assessment.useful
        meta["relevance"] = assessment.relevance
        meta["keyframe_per_shot"] = [
            {"shot": shot, "frame": frame} for shot, frame in assessment.keyframes
        ]
        call = {
            "chunk_id": card.chunk_id,
            "assessment": assessment,
            "meta": meta,
            "prompt": prompt,
            "raw_text": answer.text,
            "evidence": evidence,
        }
        self._persist_chunk_result(persist_dir, call, config_sha=resolved_cfg_sha)
        return call

    def route(
        self,
        request: HistoryRoutingRequest,
        evidence_by_chunk: dict[int, ImageEvidence],
        *,
        persist_dir=None,
        parallel: int | None = None,
    ) -> tuple[HistoryRoute, dict, list[dict]]:
        """Score every history chunk (up to ``parallel``-way concurrent) and rank."""
        started = time.time()
        pdir = pathlib.Path(persist_dir) if persist_dir is not None else None
        config_id = self.config_identity()
        config_sha = canonical_json_sha256(config_id)
        req_record = request.record()
        req_sha = canonical_json_sha256(req_record)
        if pdir is not None:
            pdir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                pdir / "request.json",
                json.dumps(req_record, indent=2, ensure_ascii=False) + "\n",
            )

        workers = self.parallel if parallel is None else max(1, int(parallel))
        cards = list(request.history)
        results_by_chunk: dict[int, dict] = {}
        first_error: BaseException | None = None

        if workers > 1 and len(cards) > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(workers, len(cards))
            ) as executor:
                future_to_id = {
                    executor.submit(
                        self.assess,
                        request,
                        card,
                        evidence_by_chunk[card.chunk_id],
                        persist_dir=pdir,
                        config_sha=config_sha,
                    ): card.chunk_id
                    for card in cards
                }
                for future in concurrent.futures.as_completed(future_to_id):
                    chunk_id = future_to_id[future]
                    try:
                        results_by_chunk[chunk_id] = future.result()
                    except BaseException as exc:  # noqa: BLE001
                        if first_error is None:
                            first_error = exc
        else:
            for card in cards:
                try:
                    results_by_chunk[card.chunk_id] = self.assess(
                        request,
                        card,
                        evidence_by_chunk[card.chunk_id],
                        persist_dir=pdir,
                        config_sha=config_sha,
                    )
                except BaseException as exc:  # noqa: BLE001
                    first_error = exc
                    break

        if first_error is not None:
            raise first_error

        # Deterministic ordering strictly by ascending chunk_id in request.history.
        calls = [results_by_chunk[card.chunk_id] for card in cards]
        assessments = [call["assessment"] for call in calls]
        route = route_from_assessments(assessments, request)
        response_models = sorted({str(call["meta"]["model"]) for call in calls if call["meta"].get("model")})
        meta = {
            **self.backend.describe(),
            "schema_version": SCHEMA_VERSION,
            "protocol": "per_chunk_keyframes_v2",
            "target_chunk_id": request.target.chunk_id,
            "request_sha256": req_sha,
            "backend_config_sha256": config_sha,
            "backend_config": config_id,
            "router_parallel": workers,
            "router_empty_retry": self.empty_retry,
            "router_timeout_drop_temperature": self.timeout_drop_temperature,
            "temperature_dropped_chunks": [
                call["chunk_id"]
                for call in calls
                if call["meta"].get("timeout_dropped_temperature")
            ],
            "empty_retried_chunks": [
                call["chunk_id"]
                for call in calls
                if call["meta"].get("empty_retries_used", 0) > 0
            ],
            "candidate_ids": list(request.candidate_ids),
            "selected_chunk_ids": list(route.selected_chunk_ids),
            "forced_selection": route.payload.get("forced_selection"),
            "no_chunk_marked_useful": route.payload.get("no_chunk_marked_useful"),
            "keyframe_per_shot": route.record()["keyframe_per_shot"],
            "calls": len(calls),
            "images_sent": sum(call["meta"]["image_count"] for call in calls),
            "total_latency_sec": round(time.time() - started, 2),
            "per_chunk": [
                {
                    "chunk_id": call["chunk_id"],
                    "relevance": call["meta"].get("relevance"),
                    "useful": call["meta"].get("useful"),
                    "image_count": call["meta"]["image_count"],
                    "keyframe_per_shot": call["meta"].get("keyframe_per_shot"),
                    "attempts": len(call["meta"].get("attempts") or []),
                    "empty_retries_used": call["meta"].get("empty_retries_used", 0),
                    "timeout_dropped_temperature": call["meta"].get(
                        "timeout_dropped_temperature", False
                    ),
                    "reused_chunk_cache": bool(call["meta"].get("reused_chunk_cache", False)),
                    "latency_sec": (
                        call["meta"]["attempts"][-1].get("latency_sec")
                        if call["meta"].get("attempts")
                        else None
                    ),
                    "usage": (
                        call["meta"]["attempts"][-1].get("usage")
                        if call["meta"].get("attempts")
                        else {}
                    ),
                }
                for call in calls
            ],
            "validation": "ok",
            "response_models": response_models,
        }
        if len(response_models) == 1:
            meta["model"] = response_models[0]
        if pdir is not None:
            _atomic_write_text(
                pdir / "route.json",
                json.dumps(route.record(), indent=2, ensure_ascii=False) + "\n",
            )
            _atomic_write_text(
                pdir / "call_meta.json",
                json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            )
        return route, meta, calls


# -- persistence helpers & strict resume validation ----------------------------


def persist_call(
    directory,
    request: HistoryRoutingRequest,
    calls,
    route: HistoryRoute,
    meta: dict,
) -> None:
    """Persist ``request.json``, per-chunk JSON/text logs, ``route.json``, and ``call_meta.json``."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    req_record = request.record()
    _atomic_write_text(
        directory / "request.json",
        json.dumps(req_record, indent=2, ensure_ascii=False) + "\n",
    )
    config_sha = meta.get("backend_config_sha256", "")
    for call in calls:
        stem = f"chunk_{call['chunk_id']:02d}"
        _atomic_write_text(directory / f"{stem}_prompt.txt", call["prompt"])
        _atomic_write_text(directory / f"{stem}_raw_response.txt", call["raw_text"])
        record = dict(call["meta"])
        record["evidence"] = call["evidence"].record()
        _atomic_write_text(
            directory / f"{stem}_call_meta.json",
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        )
        chunk_json = {
            "schema_version": SCHEMA_VERSION,
            "chunk_id": call["chunk_id"],
            "target_chunk_id": request.target.chunk_id,
            "prompt_sha256": call["meta"]["prompt_sha256"],
            "evidence_sha256": call["meta"]["evidence_sha256"],
            "backend_config_sha256": config_sha,
            "prompt": call["prompt"],
            "raw_text": call["raw_text"],
            "evidence": call["evidence"].record(),
            "meta": call["meta"],
        }
        if "assessment" in call:
            chunk_json["assessment"] = call["assessment"].record()
        _atomic_write_text(
            directory / f"{stem}.json",
            json.dumps(chunk_json, indent=2, ensure_ascii=False) + "\n",
        )
    enriched_meta = dict(meta)
    enriched_meta.setdefault("request_sha256", canonical_json_sha256(req_record))
    _atomic_write_text(
        directory / "route.json",
        json.dumps(route.record(), indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write_text(
        directory / "call_meta.json",
        json.dumps(enriched_meta, indent=2, ensure_ascii=False) + "\n",
    )


def load_persisted_route(
    directory,
    request: HistoryRoutingRequest,
    *,
    backend_config: dict | None = None,
) -> HistoryRoute | None:
    """Strictly verify and reuse a persisted ``route.json``, or return ``None`` if absent.

    Refuses (raises ``RouteRejected``) any stale route whose ``request.json``
    SHA-256 differs (candidate frame SHA-256s, prompts, ``max_memory_chunks``,
    or history changed) or whose recorded backend config (backend, model,
    base_url/url, temperature) differs from ``backend_config``.
    """
    directory = pathlib.Path(directory)
    route_path = directory / "route.json"
    if not route_path.exists():
        return None

    request_path = directory / "request.json"
    if not request_path.is_file():
        raise RouteRejected(
            f"persisted route at {route_path} is missing request.json; refusing stale reuse"
        )
    try:
        stored_request = json.loads(request_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RouteRejected(f"persisted {request_path} is not valid JSON: {error}") from error
    stored_req_sha = canonical_json_sha256(stored_request)
    expected_req_sha = canonical_json_sha256(request.record())
    if stored_req_sha != expected_req_sha:
        raise RouteRejected(
            f"stale persisted route at {route_path}: request.json SHA-256 mismatch "
            f"(stored {stored_req_sha[:12]} != current {expected_req_sha[:12]})"
        )

    if backend_config is not None:
        meta_path = directory / "call_meta.json"
        if not meta_path.is_file():
            raise RouteRejected(
                f"persisted route at {route_path} is missing call_meta.json; "
                f"cannot verify router backend config"
            )
        try:
            stored_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise RouteRejected(f"persisted {meta_path} is not valid JSON: {error}") from error
        expected_cfg_sha = canonical_json_sha256(backend_config)
        stored_cfg_sha = stored_meta.get("backend_config_sha256")
        if stored_cfg_sha is not None:
            if stored_cfg_sha != expected_cfg_sha:
                raise RouteRejected(
                    f"stale persisted route at {route_path}: backend config SHA-256 mismatch "
                    f"(stored {stored_cfg_sha[:12]} != current {expected_cfg_sha[:12]})"
                )
        else:
            for field_name in ("backend", "model", "temperature"):
                if field_name in backend_config and stored_meta.get(field_name) != backend_config[field_name]:
                    raise RouteRejected(
                        f"stale persisted route at {route_path}: {field_name} mismatch "
                        f"(stored {stored_meta.get(field_name)!r} != current {backend_config[field_name]!r})"
                    )

    payload = json.loads(route_path.read_text(encoding="utf-8"))
    stored = {
        "target_chunk_id": payload.get("target_chunk_id"),
        "selected_chunk_ids": payload.get("selected_chunk_ids", []),
        "keyframe_per_shot": payload.get("keyframe_per_shot", {}),
    }
    return validate_route(stored, request)


def load_replay_route(
    route_json_path,
    *,
    target_chunk_id: int,
    available_chunk_ids: list[int],
    max_memory_chunks: int,
    slot_frames_by_id: dict[int, int],
) -> HistoryRoute:
    """Load an offline recorded ``route.json`` for deterministic replay without an API call."""
    path = pathlib.Path(route_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"replay route file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed_target = payload.get("target_chunk_id")
    if claimed_target is not None and int(claimed_target) != int(target_chunk_id):
        raise RouteRejected(
            f"{path}: replay route is for target_chunk_id={claimed_target}, expected {target_chunk_id}"
        )
    selected = _chunk_ids(payload["selected_chunk_ids"])
    if not selected:
        raise RouteRejected(f"{path}: replay route selected_chunk_ids is empty")
    if max_memory_chunks > 0 and len(selected) > max_memory_chunks:
        raise RouteRejected(
            f"{path}: replay route selected {len(selected)} chunks > max_memory_chunks={max_memory_chunks}"
        )
    avail = set(available_chunk_ids)
    if any(cid not in avail or cid >= target_chunk_id for cid in selected):
        raise RouteRejected(
            f"{path}: replay route selected {selected} invalid for target {target_chunk_id} "
            f"(available={sorted(avail)})"
        )
    ordered = tuple(sorted(set(selected)))
    if len(ordered) != len(selected):
        raise RouteRejected(f"{path}: replay route repeats chunk ids: {selected}")

    raw_kf = payload.get("keyframe_per_shot") or {}
    if not isinstance(raw_kf, dict):
        raise RouteFormatError(f"{path}: keyframe_per_shot must be an object")
    by_chunk = {_as_int(k, what="keyframe_per_shot key"): v for k, v in raw_kf.items()}
    keyframes: dict[int, tuple[tuple[int, int], ...]] = {}
    for cid in ordered:
        if cid not in by_chunk:
            raise RouteRejected(f"{path}: selected chunk {cid} missing from keyframe_per_shot")
        entries = by_chunk[cid]
        if not isinstance(entries, list) or not entries:
            raise RouteFormatError(f"{path}: chunk {cid} keyframe_per_shot must be a non-empty list")
        pairs = []
        max_frames = slot_frames_by_id[cid]
        for entry in entries:
            if isinstance(entry, dict):
                shot = _as_int(entry["shot"], what="shot")
                frame = _as_int(entry["frame"], what="frame")
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                shot = _as_int(entry[0], what="shot")
                frame = _as_int(entry[1], what="frame")
            else:
                raise RouteFormatError(f"{path}: invalid keyframe entry {entry!r}")
            if not 0 <= frame < max_frames:
                raise RouteRejected(
                    f"{path}: chunk {cid} frame {frame} out of bounds [0, {max_frames})"
                )
            pairs.append((shot, frame))
        pairs.sort(key=lambda item: item[0])
        keyframes[cid] = tuple(pairs)

    return HistoryRoute(
        target_chunk_id=int(target_chunk_id),
        selected_chunk_ids=ordered,
        keyframes=keyframes,
        payload=payload,
    )


# -- optional local VLM routing server -----------------------------------------


def _weights_fingerprint(model_path: str) -> str:
    root = pathlib.Path(model_path)
    for candidate in ("model.safetensors.index.json", "config.json"):
        path = root / candidate
        if path.is_file():
            return f"{candidate}:{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"
    return hashlib.sha256(model_path.encode("utf-8")).hexdigest()[:16]


class LocalQwenRouterModel:
    """Resident local Qwen-VL model answering GDMA still-frame routing queries."""

    def __init__(self, model_path: str, *, device_map: str = "auto"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path = str(model_path)
        self.torch = torch
        started = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()
        self.context_window = int(
            getattr(
                getattr(self.model.config, "text_config", self.model.config),
                "max_position_embeddings",
                0,
            )
        )
        self.fingerprint = _weights_fingerprint(self.model_path)
        self.load_time_sec = round(time.time() - started, 1)
        self.lock = threading.Lock()
        print(
            f"[gdma-local] loaded {self.model_path} in {self.load_time_sec}s "
            f"fingerprint={self.fingerprint} context={self.context_window}",
            flush=True,
        )

    def answer_images(self, prompt: str, image_paths, labels=None) -> dict:
        from PIL import Image

        labels = list(labels or [])
        content = []
        for position, path in enumerate(image_paths):
            if position < len(labels):
                content.append({"type": "text", "text": labels[position]})
            content.append({"type": "image", "image": Image.open(path).convert("RGB")})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        with self.lock:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            headroom = self.context_window - prompt_tokens if self.context_window else 0
            max_new_tokens = (
                max(FALLBACK_NEW_TOKENS, headroom) if headroom > 0 else FALLBACK_NEW_TOKENS
            )
            started = time.time()
            with self.torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                )
            latency = time.time() - started
            completion = generated[0][prompt_tokens:]
            text = self.processor.decode(completion, skip_special_tokens=True)
        completion_tokens = int(completion.shape[-1])
        return {
            "text": text,
            "model": f"local_vlm:{self.fingerprint}",
            "finish_reason": "length" if completion_tokens >= max_new_tokens else "stop",
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "max_new_tokens": max_new_tokens,
                "latency_sec": round(latency, 2),
                "images": len(list(image_paths)),
            },
        }


def make_local_router_handler(model: LocalQwenRouterModel):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            print(f"[gdma-local] {self.address_string()} {fmt % args}", flush=True)

        def _reply(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") != "/health":
                self._reply(404, {"error": f"unknown path {self.path}"})
                return
            self._reply(
                200,
                {
                    "status": "ok",
                    "backend": "local_vlm",
                    "model_path": model.model_path,
                    "fingerprint": model.fingerprint,
                    "context_window": model.context_window,
                    "load_time_sec": model.load_time_sec,
                },
            )

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/route":
                self._reply(404, {"error": f"unknown path {self.path}"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = request["prompt"]
                paths = list(request["image_paths"])
            except (ValueError, KeyError, TypeError) as error:
                self._reply(400, {"error": f"bad request: {error}"})
                return
            if not paths:
                self._reply(400, {"error": "image_paths must be non-empty"})
                return
            missing = [p for p in paths if not pathlib.Path(p).exists()]
            if missing:
                self._reply(400, {"error": f"not found on router host: {missing[:3]}"})
                return
            try:
                answer = model.answer_images(prompt, paths, request.get("image_labels"))
                self._reply(200, answer)
            except Exception as error:  # noqa: BLE001
                print(
                    f"[gdma-local] generation failed: {type(error).__name__}: {error}",
                    flush=True,
                )
                self._reply(500, {"error": f"{type(error).__name__}: {error}"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a local VLM HTTP server for CineLong GDMA history routing.",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_LOCAL_MODEL,
        help="HuggingFace model ID or local path to a Qwen-VL checkpoint.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_LOCAL_HOST,
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_LOCAL_PORT)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args(argv)

    model = LocalQwenRouterModel(args.model_path, device_map=args.device_map)
    server = ThreadingHTTPServer((args.host, args.port), make_local_router_handler(model))
    print(
        f"[gdma-local] serving on {args.host}:{args.port} (POST /route, GET /health)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[gdma-local] shutting down", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

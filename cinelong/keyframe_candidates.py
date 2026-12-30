"""Candidate keyframe extraction via CLIP semantic deduplication and HPSv3 pruning.

Three stages run per generated chunk (target-independent):
1. Per-shot semantic deduplication using CLIP-L cosine distance with a dynamic
   threshold sweep (``0.10 .. 0.60`` in steps of ``0.05``) to fit the per-shot
   budget (1 candidate/s, clamped to ``[1, 4]``).
2. Per-shot quality pruning using an HPSv3 HTTP scorer, dropping candidates
   more than ``1.5`` below their shot's top score while always retaining at
   least one frame per shot.
3. Chunk-level budget pruning to at most ``min(12, S + floor(T / 4))``
   candidates (never reducing any shot below one mandatory frame).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
DEFAULT_CLIP_THRESHOLD = 0.10
DEFAULT_CLIP_THRESHOLD_STEP = 0.05
MAX_CLIP_THRESHOLD = 0.60
DEFAULT_FRAME_STRIDE = 2
DEFAULT_HPS_DROP_MARGIN = 1.5
DEFAULT_SHOT_BUDGET_SEC = 1.0
DEFAULT_MAX_PER_SHOT = 4
DEFAULT_CHUNK_BUDGET_SEC = 4.0
DEFAULT_MAX_PER_CHUNK = 12
DEFAULT_JPEG_QUALITY = 90

_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class CandidateFrame:
    """One candidate frame offered to the router, or a pruned frame with drop reason."""

    shot: int
    offset: int
    sec_in_chunk: float
    path: str
    sha256: str
    bytes: int
    clip_distance: float
    hps_mu: float | None = None
    hps_sigma: float | None = None
    kept: bool = True
    drop_reason: str | None = None

    def record(self) -> dict:
        return {
            "shot": self.shot,
            "frame": self.offset,
            "sec_in_chunk": round(self.sec_in_chunk, 3),
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "clip_distance": round(self.clip_distance, 4),
            "hpsv3_mu": None if self.hps_mu is None else round(self.hps_mu, 4),
            "hpsv3_sigma": None if self.hps_sigma is None else round(self.hps_sigma, 4),
            "kept": self.kept,
            "drop_reason": self.drop_reason,
        }


@dataclass(frozen=True)
class ShotCandidates:
    """Surviving candidate frames for one detected shot, ascending by frame offset."""

    shot: int
    start: int
    end: int
    budget: int
    clip_threshold: float
    frames: tuple[CandidateFrame, ...]

    def record(self) -> dict:
        return {
            "shot": self.shot,
            "span": [self.start, self.end],
            "budget": self.budget,
            "clip_threshold": round(self.clip_threshold, 4),
            "frames": [frame.record() for frame in self.frames],
        }


@dataclass(frozen=True)
class ChunkCandidates:
    """All candidate keyframes for one chunk together with pruning provenance."""

    chunk_id: int
    fps: int
    chunk_frames: int
    chunk_budget: int
    shots: tuple[ShotCandidates, ...]
    dropped: tuple[CandidateFrame, ...] = ()
    provenance: dict = field(default_factory=dict)

    @property
    def kept(self) -> tuple[CandidateFrame, ...]:
        return tuple(frame for shot in self.shots for frame in shot.frames)

    def offsets_for_shot(self, shot: int) -> tuple[int, ...]:
        for entry in self.shots:
            if entry.shot == shot:
                return tuple(frame.offset for frame in entry.frames)
        return ()

    def best_offset_per_shot(self) -> list[int]:
        """Highest-scoring candidate of each shot (ties break to earliest offset)."""
        return [
            min(
                entry.frames,
                key=lambda f: (-(f.hps_mu if f.hps_mu is not None else 0.0), f.offset),
            ).offset
            for entry in self.shots
        ]

    def record(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "fps": self.fps,
            "chunk_frames": self.chunk_frames,
            "chunk_budget": self.chunk_budget,
            "kept_total": len(self.kept),
            "shots": [shot.record() for shot in self.shots],
            "dropped": [frame.record() for frame in self.dropped],
            **self.provenance,
        }


class HPSv3Client:
    """Stdlib HTTP client for a local HPSv3 scoring server with connection retries."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 600.0,
        max_retries: int = 3,
        retry_wait_sec: float = 2.0,
    ):
        self.url = url.rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_wait_sec = max(0.0, float(retry_wait_sec))

    def _request_json(self, method: str, path: str, payload: dict | None = None, *, timeout: float) -> dict:
        endpoint = f"{self.url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(endpoint, data=data, method=method)
            if data is not None:
                request.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:400]
                if error.code not in _RETRYABLE_HTTP_CODES:
                    raise RuntimeError(f"HTTP {error.code} from {endpoint}: {detail}") from error
                last_error = RuntimeError(f"HTTP {error.code} from {endpoint}: {detail}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
                last_error = RuntimeError(
                    f"request to {endpoint} failed: {type(error).__name__}: {error}"
                )
            if attempt < self.max_retries and self.retry_wait_sec > 0:
                time.sleep(min(self.retry_wait_sec * (2 ** attempt), 30.0))
        assert last_error is not None
        raise last_error

    def health(self, *, timeout: float = 30.0) -> dict:
        return self._request_json("GET", "/health", timeout=min(self.timeout, timeout))

    def score(self, image_paths, prompt: str) -> tuple[list[float], list[float], str]:
        """Return ``(mu, sigma, model)`` for candidate frames scored against ``prompt``."""
        paths = [str(p) for p in image_paths]
        payload = self._request_json(
            "POST",
            "/score",
            {"image_paths": paths, "prompt": prompt},
            timeout=self.timeout,
        )
        if "error" in payload:
            raise RuntimeError(f"HPSv3 scorer reported: {payload['error']}")
        mu = payload["mu"]
        sigma = payload.get("sigma") or [None] * len(mu)
        if len(mu) != len(paths):
            raise RuntimeError(f"HPSv3 scored {len(mu)} of {len(paths)} frames")
        return mu, sigma, payload.get("model", "hpsv3")


class ClipEmbedder:
    """L2-normalized CLIP-L image feature extractor."""

    def __init__(
        self,
        model_path: str = DEFAULT_CLIP_MODEL_ID,
        *,
        device: str = "cuda",
        batch_size: int = 64,
    ):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel

        self.torch = torch
        self.model_path = str(model_path)
        self.device = device
        self.batch_size = int(batch_size)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self._dtype = dtype
        self.processor = CLIPImageProcessor.from_pretrained(self.model_path)
        self.model = CLIPModel.from_pretrained(self.model_path, torch_dtype=dtype).to(device).eval()
        config_file = pathlib.Path(self.model_path) / "config.json"
        if config_file.is_file():
            raw_cfg = config_file.read_bytes()
        else:
            raw_cfg = self.model.config.to_json_string().encode("utf-8")
        self.fingerprint = hashlib.sha256(raw_cfg).hexdigest()[:16]

    def features(self, images):
        """Return an ``(N, D)`` float32 numpy array of unit-norm feature vectors."""
        import numpy as np

        rows = []
        for begin in range(0, len(images), self.batch_size):
            batch = [image.convert("RGB") for image in images[begin : begin + self.batch_size]]
            pixels = self.processor(images=batch, return_tensors="pt")["pixel_values"]
            with self.torch.no_grad():
                output = self.model.get_image_features(
                    pixel_values=pixels.to(device=self.device, dtype=self._dtype)
                )
            features = output if self.torch.is_tensor(output) else output.pooler_output
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            rows.append(features.float().cpu().numpy())
        return np.concatenate(rows) if rows else np.zeros((0, 1), dtype="float32")

    def describe(self) -> dict:
        return {"clip_model_path": self.model_path, "clip_config_sha256": self.fingerprint}


def shot_budget(
    span_frames: int,
    fps: int,
    *,
    budget_sec: float = DEFAULT_SHOT_BUDGET_SEC,
    maximum: int = DEFAULT_MAX_PER_SHOT,
) -> int:
    """One candidate per ``budget_sec`` of shot duration, clamped to ``[1, maximum]``."""
    seconds = span_frames / max(fps, 1)
    return max(1, min(int(1 + seconds // max(budget_sec, 1e-6)), maximum))


def chunk_budget(
    shot_count: int,
    chunk_frames: int,
    fps: int,
    *,
    budget_sec: float = DEFAULT_CHUNK_BUDGET_SEC,
    maximum: int = DEFAULT_MAX_PER_CHUNK,
) -> int:
    """Chunk candidate ceiling ``min(maximum, S + floor(T / budget_sec))``, floor ``S``."""
    seconds = chunk_frames / max(fps, 1)
    grown = shot_count + int(seconds // max(budget_sec, 1e-6))
    return max(shot_count, min(grown, max(maximum, shot_count)))


def select_semantic_frames(
    features,
    offsets,
    *,
    budget: int,
    threshold: float = DEFAULT_CLIP_THRESHOLD,
    threshold_step: float = DEFAULT_CLIP_THRESHOLD_STEP,
    max_threshold: float = MAX_CLIP_THRESHOLD,
):
    """Sequential CLIP cosine-distance deduplication with dynamic threshold sweep."""
    if len(offsets) == 0:
        return [], {}, threshold
    current = float(threshold)
    while True:
        chosen, distances = [offsets[0]], {offsets[0]: 0.0}
        anchor = features[0]
        for index in range(1, len(offsets)):
            distance = float(1.0 - features[index] @ anchor)
            if distance > current:
                chosen.append(offsets[index])
                distances[offsets[index]] = distance
                anchor = features[index]
        if len(chosen) <= budget or current >= max_threshold:
            return chosen[:budget], distances, current
        current = round(current + threshold_step, 6)


def _drop_rank(frame: CandidateFrame) -> tuple:
    primary = frame.hps_mu if frame.hps_mu is not None else frame.clip_distance
    return (primary, -frame.offset)


def _write_jpeg(image, path: pathlib.Path, quality: int) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="JPEG", quality=quality)
    payload = path.read_bytes()
    return hashlib.sha256(payload).hexdigest(), len(payload)


def build_chunk_candidates(
    frames,
    shots,
    *,
    chunk_id: int,
    caption: str,
    directory,
    fps: int,
    embedder,
    scorer=None,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
    clip_threshold: float = DEFAULT_CLIP_THRESHOLD,
    clip_threshold_step: float = DEFAULT_CLIP_THRESHOLD_STEP,
    shot_budget_sec: float = DEFAULT_SHOT_BUDGET_SEC,
    max_per_shot: int = DEFAULT_MAX_PER_SHOT,
    chunk_budget_sec: float = DEFAULT_CHUNK_BUDGET_SEC,
    max_per_chunk: int = DEFAULT_MAX_PER_CHUNK,
    hps_drop_margin: float = DEFAULT_HPS_DROP_MARGIN,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> ChunkCandidates:
    """Run CLIP deduplication, HPSv3 quality pruning, and chunk-budget pruning."""
    directory = pathlib.Path(directory)
    dropped_dir = directory / "dropped"

    # Stage 1: per-shot semantic deduplication.
    sampled = []
    for span in shots:
        offsets = [offset for offset in range(span.start, span.end, max(frame_stride, 1))]
        sampled.append(offsets or [span.start])
    flat = [offset for group in sampled for offset in group]
    features = embedder.features([frames[offset] for offset in flat])
    by_offset = {offset: features[row] for row, offset in enumerate(flat)}

    per_shot = []
    for index, span in enumerate(shots):
        budget = shot_budget(
            span.end - span.start,
            fps,
            budget_sec=shot_budget_sec,
            maximum=max_per_shot,
        )
        offsets = sampled[index]
        chosen, distances, settled = select_semantic_frames(
            [by_offset[offset] for offset in offsets],
            offsets,
            budget=budget,
            threshold=clip_threshold,
            threshold_step=clip_threshold_step,
        )
        per_shot.append((index, span, budget, settled, chosen, distances))

    candidates = []
    for index, span, budget, settled, chosen, distances in per_shot:
        for offset in chosen:
            path = directory / f"s{index:02d}_f{offset:04d}.jpg"
            digest, size = _write_jpeg(frames[offset], path, jpeg_quality)
            candidates.append(
                CandidateFrame(
                    shot=index,
                    offset=offset,
                    sec_in_chunk=offset / max(fps, 1),
                    path=str(path),
                    sha256=digest,
                    bytes=size,
                    clip_distance=distances.get(offset, 0.0),
                )
            )

    # Stage 2: HPSv3 quality pruning within each shot.
    provenance = dict(embedder.describe())
    provenance["frame_stride"] = frame_stride
    provenance["clip_threshold_start"] = clip_threshold
    if scorer is not None and candidates:
        mu, sigma, model = scorer.score([frame.path for frame in candidates], caption)
        candidates = [
            CandidateFrame(**{**frame.__dict__, "hps_mu": mu[row], "hps_sigma": sigma[row]})
            for row, frame in enumerate(candidates)
        ]
        provenance["hpsv3_model"] = model
        provenance["hpsv3_drop_margin"] = hps_drop_margin
        kept = []
        for index, _, _, _, _, _ in per_shot:
            group = [frame for frame in candidates if frame.shot == index]
            if not group:
                continue
            best = max(frame.hps_mu for frame in group)
            floor = best - hps_drop_margin
            for frame in group:
                if frame.hps_mu >= floor or frame.hps_mu == best:
                    kept.append(frame)
                else:
                    kept.append(
                        CandidateFrame(
                            **{
                                **frame.__dict__,
                                "kept": False,
                                "drop_reason": "hpsv3_below_shot_margin",
                            }
                        )
                    )
        candidates = kept
    else:
        provenance["hpsv3_model"] = None

    # Stage 3: chunk-level budget pruning while preserving >= 1 frame per shot.
    budget_total = chunk_budget(
        len(shots),
        len(frames),
        fps,
        budget_sec=chunk_budget_sec,
        maximum=max_per_chunk,
    )
    alive = [frame for frame in candidates if frame.kept]
    while len(alive) > budget_total:
        counts: dict[int, int] = {}
        for frame in alive:
            counts[frame.shot] = counts.get(frame.shot, 0) + 1
        removable = [frame for frame in alive if counts[frame.shot] > 1]
        if not removable:
            break
        victim = min(removable, key=_drop_rank)
        alive = [frame for frame in alive if frame is not victim]
        candidates = [
            CandidateFrame(**{**frame.__dict__, "kept": False, "drop_reason": "chunk_budget"})
            if frame is victim
            else frame
            for frame in candidates
        ]

    final = []
    for frame in candidates:
        if frame.kept:
            final.append(frame)
            continue
        source = pathlib.Path(frame.path)
        target = dropped_dir / source.name
        dropped_dir.mkdir(parents=True, exist_ok=True)
        source.replace(target)
        final.append(CandidateFrame(**{**frame.__dict__, "path": str(target)}))

    shot_records = tuple(
        ShotCandidates(
            shot=index,
            start=span.start,
            end=span.end,
            budget=budget,
            clip_threshold=settled,
            frames=tuple(
                sorted(
                    (frame for frame in final if frame.kept and frame.shot == index),
                    key=lambda f: f.offset,
                )
            ),
        )
        for index, span, budget, settled, _, _ in per_shot
    )
    return ChunkCandidates(
        chunk_id=chunk_id,
        fps=fps,
        chunk_frames=len(frames),
        chunk_budget=budget_total,
        shots=shot_records,
        dropped=tuple(
            sorted(
                (frame for frame in final if not frame.kept),
                key=lambda f: (f.shot, f.offset),
            )
        ),
        provenance=provenance,
    )


def write_candidates(candidates: ChunkCandidates, path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(candidates.record(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

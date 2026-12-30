"""Content-difference shot boundary detector for generated video chunks.

Computes mean absolute frame-to-frame difference in HSV space over a
width-normalized copy of each frame (matching PySceneDetect's ContentDetector
metric) and partitions each chunk into contiguous ``ShotSpan`` segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

DEFAULT_THRESHOLD = 27.0
DEFAULT_MIN_SCENE_LEN = 12
DEFAULT_MIN_SHOT_FRAMES = DEFAULT_MIN_SCENE_LEN
SCORE_WIDTH = 128


@dataclass(frozen=True)
class ShotSpan:
    """Half-open ``[start, end)`` frame offset range inside a single chunk."""

    start: int
    end: int

    @property
    def frames(self) -> int:
        return self.end - self.start

    @property
    def middle(self) -> int:
        return self.start + self.frames // 2


def uniform_pick(sequence: Sequence, count: int) -> list:
    """Pick ``count`` evenly spaced items including both ends, without repeats."""
    items = list(sequence)
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return items
    if count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (count - 1)
    picked = []
    for idx in range(count):
        value = items[round(idx * step)]
        if value not in picked:
            picked.append(value)
    return picked


def _hsv_frames(frames, width: int) -> np.ndarray:
    import cv2

    stack = []
    for frame in frames:
        array = np.asarray(
            frame.convert("RGB") if hasattr(frame, "convert") else frame,
            dtype=np.uint8,
        )
        height = max(1, round(array.shape[0] * width / array.shape[1]))
        small = cv2.resize(array, (width, height), interpolation=cv2.INTER_AREA)
        stack.append(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    return np.stack(stack).astype(np.int16)


def content_scores(frames, *, width: int = SCORE_WIDTH) -> np.ndarray:
    """Return per-transition HSV mean absolute difference in ``[0, 255]``."""
    if len(frames) < 2:
        return np.zeros(0, dtype=np.float32)
    hsv = _hsv_frames(frames, width)
    return np.abs(np.diff(hsv, axis=0)).mean(axis=(1, 2, 3)).astype(np.float32)


def detect_shot_spans(
    frames,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_scene_len: int = DEFAULT_MIN_SCENE_LEN,
    min_shot_frames: int | None = None,
    scores: np.ndarray | None = None,
) -> list[ShotSpan]:
    """Partition a chunk into shot spans. Always returns at least one span when non-empty."""
    min_len = min_scene_len if min_shot_frames is None else int(min_shot_frames)
    count = len(frames) if scores is None else len(scores) + 1
    if count <= 0:
        return []
    if scores is None:
        scores = content_scores(frames)
    cuts = []
    for index, score in enumerate(scores):
        boundary = index + 1
        previous = cuts[-1] if cuts else 0
        if (
            score > threshold
            and boundary - previous >= min_len
            and count - boundary >= min_len
        ):
            cuts.append(boundary)
    bounds = [0, *cuts, count]
    return [ShotSpan(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def thin_shots(shots: Sequence[ShotSpan], limit: int) -> list[ShotSpan]:
    """Uniformly thin detected shots to at most ``limit`` entries (``0`` = unlimited)."""
    shots_list = list(shots)
    if not shots_list:
        raise ValueError("one keyframe per shot requires at least one detected shot")
    if not limit or len(shots_list) <= limit:
        return shots_list
    return [shots_list[idx] for idx in uniform_pick(range(len(shots_list)), limit)]

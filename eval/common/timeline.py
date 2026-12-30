"""Canonical rollout timeline reader & frame-count verifier (Contract 2).

Constructs exact per-chunk frame spans and inter-chunk seam timestamps strictly
from actual per-slot ``output_frames`` (eliminating 344 vs 345 frame drift on
first-frame-chained rollouts). Supports:
  1. Contract 2 ``<rollout_dir>/<case_id>/rollout.json`` (top-level ``fps``,
     ``stitched_frames``, and ``slots[].output_frames``).
  2. Legacy reference ``rollout.json`` fallback (reading actual
     ``output_frames`` from ``steps_log[]`` when absent from ``slots[]``).
  3. Explicit ``<case_id>.timeline.json`` (``calls`` / ``chunks`` / ``requests``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .manifest import Case, load_manifest, select_cases
from .media import probe

_CHUNK_RE = re.compile(r"^(.+?_c\d+)(?=_|$)")
_LIST_KEYS = ("calls", "requests", "chunks", "segments")
DEFAULT_FPS = 24.0


@dataclass
class SlotSpan:
    index: int
    chunk_index: int
    start_frame: int
    end_frame: int
    frames: int
    output_frames: int
    start_sec: float
    end_sec: float
    chunk_mp4: Optional[Path] = None


@dataclass
class ModelTimeline:
    case_id: str
    video: Path
    fps: float
    slots: List[SlotSpan]
    spans: Dict[int, Tuple[float, float]]
    manifest_spans: Dict[int, Tuple[float, float]]
    complete: bool
    n_chunks_manifest: int
    stitched_frames: Optional[int] = None
    shot_starts: Dict[int, Dict[int, float]] = field(default_factory=dict)
    has_audio: Optional[bool] = None
    calls: List[dict] = field(default_factory=list)
    rollout_json: Optional[Path] = None
    recomputed_from_output_frames: bool = False

    @property
    def total_frames(self) -> int:
        return sum(s.output_frames for s in self.slots)

    @property
    def chunk_indices(self) -> List[int]:
        return sorted(self.spans)

    def chunk_span(self, k: int) -> Optional[Tuple[float, float]]:
        return self.spans.get(k)

    def chunk_slot(self, k: int) -> Optional[SlotSpan]:
        for s in self.slots:
            if s.chunk_index == k:
                return s
        return None

    def chunk_video_path(self, k: int) -> Optional[Path]:
        slot = self.chunk_slot(k)
        if slot is not None and slot.chunk_mp4 is not None and slot.chunk_mp4.exists():
            return slot.chunk_mp4
        return None

    def has_chunk(self, k: int) -> bool:
        return k in self.spans

    def boundary_time(self, k: int) -> Optional[float]:
        """Exact timestamp (seconds) of the seam between chunk k-1 and chunk k."""
        if k not in self.spans or (k - 1) not in self.spans:
            return None
        return self.spans[k][0]

    def seam_times(self) -> List[Tuple[int, float]]:
        """List of ``(chunk_index, seam_sec)`` in playback order for all seams k >= 1."""
        seams: List[Tuple[int, float]] = []
        for slot in self.slots[1:]:
            seams.append((slot.chunk_index, slot.start_sec))
        return seams

    def seam_samples(self, rate: int = 32000) -> List[Tuple[int, int]]:
        """Exact audio seam sample offsets matching per-slot ``round(output_frames / fps * rate)``."""
        seams: List[Tuple[int, int]] = []
        acc = 0
        for i, slot in enumerate(self.slots):
            if i > 0:
                seams.append((slot.chunk_index, acc))
            acc += int(round(slot.output_frames / self.fps * rate))
        return seams

    def cut_time_out(self, k: int, offset_sec: float) -> Optional[float]:
        span = self.spans.get(k)
        if span is None:
            return None
        return min(span[0] + offset_sec, span[1])

    def shot_start_out(self, k: int, shot_index: int, offset_sec: float) -> Optional[float]:
        s = self.shot_starts.get(k, {}).get(shot_index)
        if s is not None:
            span = self.spans.get(k)
            return min(max(s, span[0]), span[1]) if span else s
        return self.cut_time_out(k, offset_sec)

    def gt_cut_times_out(self, case: Case, chunk_index: Optional[int] = None) -> List[float]:
        """All expected cut times on the output timeline: ``cut`` seams + internal shot starts."""
        out: List[float] = []
        for ch in case.chunks:
            if chunk_index is not None and ch.chunk_index != chunk_index:
                continue
            if ch.chunk_index not in self.spans:
                continue
            if ch.continuity == "cut" and chunk_index is None:
                out.append(self.spans[ch.chunk_index][0])
            for sh in ch.shots[1:]:
                t = self.shot_start_out(ch.chunk_index, sh.index, sh.start_sec)
                if t is not None:
                    out.append(t)
        return sorted(out)

    def total_sec(self) -> float:
        return max((e for _, e in self.spans.values()), default=0.0)

    @staticmethod
    def from_rollout_json(
        rollout_json: Path,
        case: Case,
        video_path: Optional[Path] = None,
        verify_frames: bool = False,
        ffprobe: Optional[str] = None,
    ) -> "ModelTimeline":
        """Build timeline from Contract 2 (or legacy) ``rollout.json`` using actual ``output_frames``."""
        rollout_json = Path(rollout_json)
        sample_dir = rollout_json.parent
        meta = json.loads(rollout_json.read_text(encoding="utf-8"))
        video = Path(video_path) if video_path is not None else (sample_dir / "rollout.mp4")

        fps = float(meta.get("fps") or DEFAULT_FPS)
        raw_slots = list(meta.get("slots") or [])
        if not raw_slots:
            raise ValueError(f"rollout.json has no slots: {rollout_json}")

        # Sort slots by index / slot / chunk_index to preserve playback order.
        raw_slots.sort(key=lambda s: int(s.get("index", s.get("slot", s.get("chunk_index", 0)))))

        # Legacy fallback map: steps_log[*].output_frames keyed by slot index.
        steps_output_by_slot: Dict[int, int] = {}
        for step in meta.get("steps_log") or []:
            if "output_frames" in step and step.get("slot") is not None:
                steps_output_by_slot[int(step["slot"])] = int(step["output_frames"])

        manifest_idx = [c.chunk_index for c in case.chunks]
        manifest_spans = {c.chunk_index: (c.start_sec, c.end_sec) for c in case.chunks}

        slots: List[SlotSpan] = []
        spans: Dict[int, Tuple[float, float]] = {}
        calls: List[dict] = []
        recomputed = False
        cursor = 0

        for i, raw in enumerate(raw_slots):
            slot_idx = int(raw.get("index", raw.get("slot", i)))
            nominal_frames = int(raw.get("frames", raw.get("output_frames", 0)))
            if raw.get("output_frames") is not None:
                actual_frames = int(raw["output_frames"])
            elif slot_idx in steps_output_by_slot:
                actual_frames = steps_output_by_slot[slot_idx]
            else:
                actual_frames = nominal_frames

            if actual_frames <= 0:
                raise ValueError(f"Non-positive output_frames ({actual_frames}) at slot {slot_idx} in {rollout_json}")

            if raw.get("start_frame") is not None and int(raw["start_frame"]) != cursor:
                recomputed = True

            start_frame = cursor
            end_frame = cursor + actual_frames
            cursor = end_frame

            k = int(raw.get("chunk_index", slot_idx))
            if k not in manifest_idx and i < len(manifest_idx):
                k = manifest_idx[i]

            start_sec = start_frame / fps
            end_sec = end_frame / fps
            chunk_rel = raw.get("chunk_mp4") or f"chunk_{slot_idx:02d}.mp4"
            chunk_path = sample_dir / str(chunk_rel)

            slots.append(
                SlotSpan(
                    index=slot_idx,
                    chunk_index=k,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    frames=nominal_frames or actual_frames,
                    output_frames=actual_frames,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    chunk_mp4=chunk_path if chunk_path.exists() else None,
                )
            )
            spans[k] = (start_sec, end_sec)
            calls.append(
                {
                    "chunk_index": k,
                    "t0": start_sec,
                    "t1": end_sec,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "output_frames": actual_frames,
                    "shot_index": None,
                    "shot_indices": None,
                    "part": 0,
                }
            )

        stitched_frames = meta.get("stitched_frames")
        if stitched_frames is not None:
            stitched_frames = int(stitched_frames)
            if stitched_frames != cursor:
                raise ValueError(
                    f"Frame accounting mismatch in {rollout_json}: "
                    f"stitched_frames={stitched_frames} != sum(slot.output_frames)={cursor}"
                )

        tl = ModelTimeline(
            case_id=case.case_id,
            video=video,
            fps=fps,
            slots=slots,
            spans=spans,
            manifest_spans=manifest_spans,
            complete=len(slots) == len(case.chunks),
            n_chunks_manifest=len(case.chunks),
            stitched_frames=stitched_frames,
            has_audio=None,
            calls=calls,
            rollout_json=rollout_json,
            recomputed_from_output_frames=recomputed,
        )
        if verify_frames:
            verify_video_frame_count(video, tl, ffprobe=ffprobe)
        return tl

    @staticmethod
    def from_timeline_json(
        timeline_json: Path,
        case: Case,
        video_path: Optional[Path] = None,
        verify_frames: bool = False,
        ffprobe: Optional[str] = None,
    ) -> "ModelTimeline":
        """Build timeline from an explicit ``<case_id>.timeline.json`` file."""
        timeline_json = Path(timeline_json)
        tl_data = json.loads(timeline_json.read_text(encoding="utf-8"))
        video = Path(video_path) if video_path is not None else timeline_json.with_name(f"{case.case_id}.mp4")

        entries = None
        for key in _LIST_KEYS:
            if isinstance(tl_data.get(key), list) and tl_data[key]:
                entries = tl_data[key]
                break
        if entries is None:
            raise ValueError(f"No call/chunk list found in {timeline_json}")

        fps = float(tl_data.get("fps") or (tl_data.get("concat_probe") or {}).get("fps") or DEFAULT_FPS)
        manifest_spans = {c.chunk_index: (c.start_sec, c.end_sec) for c in case.chunks}

        spans_mut: Dict[int, List[float]] = {}
        frame_bounds: Dict[int, List[int]] = {}
        shot_starts: Dict[int, Dict[int, float]] = {}
        calls: List[dict] = []
        prev_k: Optional[int] = None
        prev_last_shot: Optional[int] = None

        for idx, e in enumerate(entries):
            k = e.get("chunk_index")
            if k is None:
                cid = str(e.get("chunk_id") or e.get("name") or "")
                m = _CHUNK_RE.match(cid)
                if not m:
                    continue
                k = int(m.group(1).rsplit("_c", 1)[1])
            k = int(k)

            if e.get("output_frames") is not None and e.get("start_frame") is not None:
                f0 = int(e["start_frame"])
                nf = int(e["output_frames"])
                f1 = f0 + nf
                s, en = f0 / fps, f1 / fps
            elif e.get("start_frame") is not None and e.get("end_frame") is not None:
                f0, f1 = int(e["start_frame"]), int(e["end_frame"])
                s, en = f0 / fps, f1 / fps
            else:
                s, en = float(e["start_sec"]), float(e["end_sec"])
                f0, f1 = int(round(s * fps)), int(round(en * fps))

            if k in spans_mut:
                spans_mut[k][0] = min(spans_mut[k][0], s)
                spans_mut[k][1] = max(spans_mut[k][1], en)
                frame_bounds[k][0] = min(frame_bounds[k][0], f0)
                frame_bounds[k][1] = max(frame_bounds[k][1], f1)
            else:
                spans_mut[k] = [s, en]
                frame_bounds[k] = [f0, f1]

            si_raw = e.get("shot_indices")
            calls.append(
                {
                    "chunk_index": k,
                    "t0": s,
                    "t1": en,
                    "shot_index": int(e["shot_index"]) if e.get("shot_index") is not None else None,
                    "shot_indices": [int(x) for x in si_raw] if isinstance(si_raw, list) and si_raw else None,
                    "part": int(e.get("part", 0) or 0),
                }
            )

            if e.get("shot_index") is not None:
                if int(e.get("part", 0) or 0) == 0:
                    shot_starts.setdefault(k, {}).setdefault(int(e["shot_index"]), s)
                prev_k, prev_last_shot = k, int(e["shot_index"])
            elif isinstance(si_raw, list) and si_raw:
                si = [int(x) for x in si_raw]
                if prev_k != k or prev_last_shot != si[0]:
                    shot_starts.setdefault(k, {}).setdefault(si[0], s)
                for j, off in zip(si[1:], e.get("cut_times_sec_local") or []):
                    shot_starts.setdefault(k, {}).setdefault(j, min(s + float(off), en))
                prev_k, prev_last_shot = k, si[-1]

        slots: List[SlotSpan] = []
        for idx, k in enumerate(sorted(spans_mut, key=lambda kk: spans_mut[kk][0])):
            f0, f1 = frame_bounds[k]
            nf = max(1, f1 - f0)
            slots.append(
                SlotSpan(
                    index=idx,
                    chunk_index=k,
                    start_frame=f0,
                    end_frame=f1,
                    frames=nf,
                    output_frames=nf,
                    start_sec=spans_mut[k][0],
                    end_sec=spans_mut[k][1],
                    chunk_mp4=None,
                )
            )

        spans = {k: (v[0], v[1]) for k, v in spans_mut.items()}
        cp = tl_data.get("concat_probe") or tl_data.get("ffprobe") or {}
        has_audio = cp.get("has_audio")
        tl = ModelTimeline(
            case_id=case.case_id,
            video=video,
            fps=fps,
            slots=slots,
            spans=spans,
            manifest_spans=manifest_spans,
            complete=bool(tl_data.get("complete", True)) and len(spans) == len(case.chunks),
            n_chunks_manifest=len(case.chunks),
            stitched_frames=sum(s.output_frames for s in slots),
            shot_starts=shot_starts,
            has_audio=has_audio,
            calls=sorted(calls, key=lambda c: (c["t0"], c["t1"])),
        )
        if verify_frames:
            verify_video_frame_count(video, tl, ffprobe=ffprobe)
        return tl

    @staticmethod
    def load(
        rollout_dir: str | Path,
        case: Case,
        verify_frames: bool = False,
        ffprobe: Optional[str] = None,
    ) -> Optional["ModelTimeline"]:
        """Discover and load a case timeline from ``rollout_dir``.

        Checks in order:
          1. ``<rollout_dir>/<case_id>/rollout.json`` (+ ``rollout.mp4``)
          2. ``<rollout_dir>/<case_id>/<case_id>.timeline.json`` (+ ``<case_id>.mp4``)
          3. ``<rollout_dir>/<case_id>.timeline.json`` (+ ``<case_id>.mp4``)
        """
        root = Path(rollout_dir)
        case_dir = root / case.case_id

        rollout_json = case_dir / "rollout.json"
        if rollout_json.is_file():
            video = case_dir / "rollout.mp4"
            if not video.is_file():
                alt = case_dir / f"{case.case_id}.mp4"
                if alt.is_file():
                    video = alt
            return ModelTimeline.from_rollout_json(
                rollout_json, case, video_path=video, verify_frames=verify_frames, ffprobe=ffprobe
            )

        nested_tl = case_dir / f"{case.case_id}.timeline.json"
        if nested_tl.is_file():
            return ModelTimeline.from_timeline_json(
                nested_tl,
                case,
                video_path=case_dir / f"{case.case_id}.mp4",
                verify_frames=verify_frames,
                ffprobe=ffprobe,
            )

        flat_tl = root / f"{case.case_id}.timeline.json"
        if flat_tl.is_file():
            return ModelTimeline.from_timeline_json(
                flat_tl,
                case,
                video_path=root / f"{case.case_id}.mp4",
                verify_frames=verify_frames,
                ffprobe=ffprobe,
            )

        return None


def verify_video_frame_count(
    video_path: str | Path,
    timeline: ModelTimeline,
    actual_frames: Optional[int] = None,
    ffprobe: Optional[str] = None,
) -> int:
    """Assert ``sum(slot.output_frames) == actual_video_frames``; raise ValueError loudly on mismatch."""
    expected = sum(s.output_frames for s in timeline.slots)
    if timeline.stitched_frames is not None and timeline.stitched_frames != expected:
        raise ValueError(
            f"[{timeline.case_id}] Timeline stitched_frames={timeline.stitched_frames} "
            f"!= sum(slot.output_frames)={expected}"
        )

    if actual_frames is None:
        vpath = Path(video_path)
        if not vpath.is_file():
            raise FileNotFoundError(f"[{timeline.case_id}] Video file not found: {vpath}")
        info = probe(vpath, ffprobe=ffprobe)
        actual_frames = info.get("nb_frames")
        if actual_frames is None or actual_frames <= 0:
            raise ValueError(f"[{timeline.case_id}] Could not determine video frame count for {vpath}")

    if int(actual_frames) != expected:
        raise ValueError(
            f"[{timeline.case_id}] Video frame count mismatch for {video_path}: "
            f"actual_video_frames={int(actual_frames)} != sum(slot.output_frames)={expected} "
            f"(slots={[s.output_frames for s in timeline.slots]})"
        )
    return int(actual_frames)


def load_benchmark_cases(
    benchmark: str = "bench30",
    cases: Optional[Sequence[str]] = None,
    benchmark_root: Optional[str | Path] = None,
) -> List[Case]:
    """Uniform loader for both ``bench30`` and ``longer15`` benchmarks."""
    manifest = load_manifest(benchmark=benchmark, benchmark_root=benchmark_root)
    return select_cases(manifest, cases)

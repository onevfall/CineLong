"""Track 1.1 — Shot-cut adherence (Cut F1) and shot-unit segmentation.

Default detector matches the paper protocol directly without any external
calibration file: ``AdaptiveDetector(threshold=3.0, min_scene_len=12)``.
Uses one-to-one Hungarian matching at 0.5 s tolerance (1.0 s also reported).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.io import fnum
from ..common.manifest import Case, Chunk
from ..common.paths import scratch_dir
from ..common.timeline import ModelTimeline

DEFAULT_DETECTOR: Dict[str, object] = {
    "detector": "adaptive",
    "threshold": 3.0,
    "min_scene_len": 12,
}
BOUNDARY_TOL: float = 0.5
CUT_TOLS: Tuple[float, ...] = (0.5, 1.0)
MIN_SHOT_SEC: float = 0.5


def compute_frame_scores(video: Path, cache_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Compute per-frame PySceneDetect ``content_val`` series (cached on scratch)."""
    video = Path(video)
    cdir = Path(cache_dir) if cache_dir is not None else (scratch_dir() / "scene_stats")
    cdir.mkdir(parents=True, exist_ok=True)
    st = video.stat()
    h = hashlib.sha256(f"{video.resolve()}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:12]
    cache = cdir / f"{video.stem}_{h}.csv"
    if not cache.exists():
        from scenedetect import ContentDetector, SceneManager, StatsManager, open_video

        vid = open_video(str(video))
        sm = StatsManager()
        mgr = SceneManager(sm)
        mgr.add_detector(ContentDetector(threshold=27.0))
        mgr.detect_scenes(vid, show_progress=False)
        sm.save_to_csv(str(cache))

    frames, times, vals = [], [], []
    with cache.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            frames.append(int(row["Frame Number"]))
            vals.append(float(row["content_val"]))
            hh, mm, ss = row["Timecode"].split(":")
            times.append(int(hh) * 3600 + int(mm) * 60 + float(ss))

    frames_arr = np.asarray(frames, dtype=np.int64)
    times_arr = np.asarray(times, dtype=np.float64)
    vals_arr = np.asarray(vals, dtype=np.float64)
    order = np.argsort(frames_arr)
    return {"frame": frames_arr[order], "time": times_arr[order], "content_val": vals_arr[order]}


def cuts_with_frames_from_scores(
    scores: Dict[str, np.ndarray],
    detector: str = "adaptive",
    threshold: float = 3.0,
    min_scene_len: int = 12,
    window_width: int = 2,
    min_content_val: float = 15.0,
) -> Tuple[List[float], List[int]]:
    """Derive shot cut timestamps (seconds) and 0-based frame indices from ``content_val``."""
    cv = np.asarray(scores["content_val"], dtype=np.float64)
    t = np.asarray(scores["time"], dtype=np.float64)
    f = np.asarray(scores["frame"], dtype=np.int64)
    n = len(cv)
    if n == 0:
        return [], []

    # PySceneDetect CSV Frame Number is 1-based when starting at 1; normalize to 0-based frame index.
    frame_base = 1 if int(f[0]) == 1 else 0

    if detector == "content":
        trig = cv >= threshold
    elif detector == "adaptive":
        ratio = np.zeros(n, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - window_width)
            hi = min(n, i + window_width + 1)
            neighbors = [cv[j] for j in range(lo, hi) if j != i]
            denom = float(np.mean(neighbors)) if neighbors else 0.0
            ratio[i] = cv[i] / denom if denom > 1e-5 else (255.0 if cv[i] > 1e-5 else 0.0)
        trig = (ratio >= threshold) & (cv >= min_content_val)
    else:
        raise ValueError(f"Unsupported detector {detector!r}; expected 'adaptive' or 'content'")

    cuts: List[float] = []
    cut_frames: List[int] = []
    last = -10**9
    for i in range(1, n):
        if trig[i] and (i - last) >= min_scene_len:
            cuts.append(float(t[i]))
            cut_frames.append(int(f[i]) - frame_base)
            last = i
    return cuts, cut_frames


def cuts_from_scores(
    scores: Dict[str, np.ndarray],
    detector: str = "adaptive",
    threshold: float = 3.0,
    min_scene_len: int = 12,
    window_width: int = 2,
    min_content_val: float = 15.0,
) -> List[float]:
    """Derive shot cut timestamps (seconds) from a per-frame ``content_val`` series."""
    cuts, _ = cuts_with_frames_from_scores(
        scores,
        detector=detector,
        threshold=threshold,
        min_scene_len=min_scene_len,
        window_width=window_width,
        min_content_val=min_content_val,
    )
    return cuts


def detect_cuts_and_frames(
    video: Path, cfg: Optional[dict] = None, cache_dir: Optional[Path] = None
) -> Tuple[List[float], List[int]]:
    """Detect shot cut timestamps and 0-based frame indices in ``video``."""
    merged = {**DEFAULT_DETECTOR, **(cfg or {})}
    scores = compute_frame_scores(Path(video), cache_dir=cache_dir)
    return cuts_with_frames_from_scores(
        scores,
        detector=str(merged["detector"]),
        threshold=float(merged["threshold"]),
        min_scene_len=int(merged["min_scene_len"]),
    )


def detect_cuts(video: Path, cfg: Optional[dict] = None, cache_dir: Optional[Path] = None) -> List[float]:
    """Detect shot cuts in ``video`` using AdaptiveDetector(threshold=3.0, min_scene_len=12) by default."""
    cuts, _ = detect_cuts_and_frames(video, cfg=cfg, cache_dir=cache_dir)
    return cuts


def match_cuts(
    gt: Sequence[float],
    det: Sequence[float],
    tol: float = 0.5,
) -> Tuple[int, int, int, List[Tuple[int, int]]]:
    """One-to-one Hungarian matching on ``|gt - det|`` gated by ``tol`` seconds."""
    gt_list = [float(x) for x in gt]
    det_list = [float(x) for x in det]
    if not gt_list or not det_list:
        return 0, len(det_list), len(gt_list), []

    from scipy.optimize import linear_sum_assignment

    g_arr = np.asarray(gt_list, dtype=np.float64)[:, None]
    d_arr = np.asarray(det_list, dtype=np.float64)[None, :]
    cost = np.abs(g_arr - d_arr)
    big = 1e6
    gated = np.where(cost <= tol + 1e-12, cost, big)
    ri, ci = linear_sum_assignment(gated)
    pairs = [(int(i), int(j)) for i, j in zip(ri, ci) if gated[i, j] < big]
    tp = len(pairs)
    return tp, len(det_list) - tp, len(gt_list) - tp, pairs


def prf(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    p = tp / (tp + fp) if (tp + fp) > 0 else None
    r = tp / (tp + fn) if (tp + fn) > 0 else None
    if p is not None and r is not None and (p + r) > 0:
        f = 2.0 * p * r / (p + r)
    elif (tp + fp + fn) > 0:
        f = 0.0
    else:
        f = None
    return p, r, f


def evaluate_case(
    case: Case,
    tl: ModelTimeline,
    det_cuts: Sequence[float],
    boundary_tol: float = BOUNDARY_TOL,
    tols: Sequence[float] = CUT_TOLS,
    det_cut_frames: Optional[Sequence[int]] = None,
) -> Tuple[List[dict], List[dict], dict]:
    """Evaluate shot-cut adherence for one case on the output video timeline."""
    det_sorted = sorted(float(c) for c in det_cuts)
    det_frames_sorted = (
        sorted(int(f) for f in det_cut_frames)
        if det_cut_frames is not None
        else [int(round(c * tl.fps)) for c in det_sorted]
    )
    gt_all = tl.gt_cut_times_out(case)
    boundary_times = [b for b in (tl.boundary_time(k) for k in tl.chunk_indices if k >= 1) if b is not None]

    def _near_boundary(t: float) -> bool:
        return any(abs(t - b) <= boundary_tol for b in boundary_times)

    chunk_rows: List[dict] = []
    boundary_rows: List[dict] = []
    n_missing = 0

    for ch in case.chunks:
        span = tl.chunk_span(ch.chunk_index)
        if span is None:
            n_missing += 1
            continue
        os_, oe = span
        det_in = [c for c in det_sorted if os_ + boundary_tol < c < oe - boundary_tol and not _near_boundary(c)]
        gt_in = tl.gt_cut_times_out(case, ch.chunk_index)
        row = {
            "case_id": case.case_id,
            "chunk_id": ch.chunk_id,
            "chunk_index": ch.chunk_index,
            "continuity": ch.continuity,
            "out_start": fnum(os_),
            "out_end": fnum(oe),
            "n_shots_gt": ch.n_shots,
            "n_shots_det": len(det_in) + 1,
            "shot_count_exact": int(len(det_in) + 1 == ch.n_shots),
            "shot_count_abs_diff": abs(len(det_in) + 1 - ch.n_shots),
            "gt_cuts_out": [fnum(g, 3) for g in gt_in],
            "det_cuts_out": [fnum(c, 3) for c in det_in],
        }
        for tol in tols:
            tp, fp, fn, _ = match_cuts(gt_in, det_in, tol)
            row[f"tp@{tol}"] = tp
            row[f"fp@{tol}"] = fp
            row[f"fn@{tol}"] = fn
        chunk_rows.append(row)

    for k, cont, _ in case.boundaries():
        b = tl.boundary_time(k)
        if b is None or cont != "no_cut":
            continue
        has_cut = any(abs(c - b) <= boundary_tol for c in det_sorted)
        boundary_rows.append(
            {
                "case_id": case.case_id,
                "chunk_index": k,
                "continuity": cont,
                "boundary_out_sec": fnum(b),
                "det_cut_within_tol": int(has_cut),
                "nearest_det_cut_dt": fnum(min((abs(c - b) for c in det_sorted), default=None)),
                "pass": int(not has_cut),
            }
        )

    case_row: dict = {
        "case_id": case.case_id,
        "n_chunks": len(case.chunks),
        "n_chunks_eval": len(chunk_rows),
        "n_chunks_missing": n_missing,
        "n_det_cuts_total": len(det_sorted),
        "n_gt_cuts_total": len(gt_all),
        "shot_count_exact_rate": fnum(np.mean([r["shot_count_exact"] for r in chunk_rows])) if chunk_rows else None,
        "shot_count_abs_diff_mean": fnum(np.mean([r["shot_count_abs_diff"] for r in chunk_rows])) if chunk_rows else None,
        "detector_cfg": dict(DEFAULT_DETECTOR),
        "det_cuts_all": [round(x, 4) for x in det_sorted],
        "det_cut_frames_all": det_frames_sorted,
    }
    for tol in tols:
        # Headline case-wide Cut F1 matches ALL required cuts (cut seams + internal cuts) against all detections.
        tp_all, fp_all, fn_all, _ = match_cuts(gt_all, det_sorted, tol)
        p_all, r_all, f_all = prf(tp_all, fp_all, fn_all)
        case_row[f"cut_precision@{tol}"] = fnum(p_all)
        case_row[f"cut_recall@{tol}"] = fnum(r_all)
        case_row[f"cut_f1@{tol}"] = fnum(f_all)
        # Retain per-chunk internal-only matching separately as diagnostic columns.
        tp_in = sum(r[f"tp@{tol}"] for r in chunk_rows)
        fp_in = sum(r[f"fp@{tol}"] for r in chunk_rows)
        fn_in = sum(r[f"fn@{tol}"] for r in chunk_rows)
        p_in, r_in, f_in = prf(tp_in, fp_in, fn_in)
        case_row[f"inner_cut_precision@{tol}"] = fnum(p_in)
        case_row[f"inner_cut_recall@{tol}"] = fnum(r_in)
        case_row[f"inner_cut_f1@{tol}"] = fnum(f_in)
    case_row["cut_f1"] = case_row.get("cut_f1@0.5")
    case_row["boundary_no_cut_n"] = len(boundary_rows)
    case_row["boundary_no_cut_pass_rate"] = fnum(np.mean([r["pass"] for r in boundary_rows])) if boundary_rows else None
    return chunk_rows, boundary_rows, case_row


# --------------------------------------------------------------------------- shared shot-unit segmentation
def _single_shot(call: dict) -> Optional[int]:
    if call.get("shot_index") is not None:
        return int(call["shot_index"])
    si = call.get("shot_indices")
    return int(si[0]) if si and len(si) == 1 else None


def _calls(tl: ModelTimeline) -> List[dict]:
    if tl.calls:
        return tl.calls
    return [
        {"chunk_index": k, "t0": a, "t1": b, "shot_index": None, "shot_indices": None, "part": 0}
        for k, (a, b) in sorted(tl.spans.items(), key=lambda kv: kv[1][0])
    ]


def needs_shot_cut(tl: ModelTimeline) -> bool:
    return any(_single_shot(c) is None for c in _calls(tl))


def scripted_spans(ch: Chunk, tl: ModelTimeline) -> List[Tuple[int, float, float]]:
    span = tl.chunk_span(ch.chunk_index)
    if span is None:
        return []
    starts = [tl.shot_start_out(ch.chunk_index, sh.index, sh.start_sec) for sh in ch.shots]
    starts = [span[0] if s is None else s for s in starts]
    return [(sh.index, starts[i], starts[i + 1] if i + 1 < len(starts) else span[1]) for i, sh in enumerate(ch.shots)]


def shot_units(
    case: Case,
    tl: ModelTimeline,
    det_cuts: Sequence[float],
    min_sec: float = MIN_SHOT_SEC,
    boundary_tol: float = BOUNDARY_TOL,
    drop_unsplit: bool = True,
    det_cut_frames: Optional[Sequence[int]] = None,
) -> Tuple[List[dict], dict]:
    """Partition an output video into detected shot units aligned to scripted shots.

    Preserves exact integer ``[start_frame, end_frame)`` boundaries from ``ModelTimeline``
    and detected cut frames so downstream frame-exact slicing has zero rounding drift.
    """
    chunks = {ch.chunk_index: ch for ch in case.chunks}
    fps = float(tl.fps or 24.0)
    if det_cut_frames is not None:
        det_pairs = sorted((int(f), float(f) / fps) for f in det_cut_frames)
    else:
        det_pairs = sorted((int(round(float(x) * fps)), float(x)) for x in (det_cuts or []))
    merged: Dict[Tuple[int, int], List[int]] = {}
    units: List[dict] = []
    split_segments: Dict[int, int] = {}

    for call in _calls(tl):
        k = call["chunk_index"]
        if k not in chunks:
            continue
        call_f0 = (
            int(call["start_frame"])
            if call.get("start_frame") is not None
            else int(round(float(call["t0"]) * fps))
        )
        call_f1 = (
            int(call["end_frame"])
            if call.get("end_frame") is not None
            else int(round(float(call["t1"]) * fps))
        )
        one = _single_shot(call)
        if one is not None:
            sp = merged.setdefault((k, one), [call_f0, call_f1])
            sp[0] = min(sp[0], call_f0)
            sp[1] = max(sp[1], call_f1)
            continue
        tol_frames = boundary_tol * fps
        inner_frames = sorted(
            {
                f_idx
                for f_idx, t_sec in det_pairs
                if (call_f0 + tol_frames) < f_idx < (call_f1 - tol_frames)
                and (call["t0"] + boundary_tol) < t_sec < (call["t1"] - boundary_tol)
            }
        )
        split_segments[k] = split_segments.get(k, 0) + len(inner_frames) + 1
        frame_edges = [call_f0] + inner_frames + [call_f1]
        spans = scripted_spans(chunks[k], tl)
        for fa, fb in zip(frame_edges[:-1], frame_edges[1:]):
            if fb <= fa:
                continue
            a, b = fa / fps, fb / fps
            ov = [max(0.0, min(b, e) - max(a, s)) for _, s, e in spans]
            idx = spans[int(np.argmax(ov))][0] if ov and max(ov) > 0 else None
            units.append(
                {
                    "chunk_index": k,
                    "manifest_shot": idx,
                    "start_frame": int(fa),
                    "end_frame": int(fb),
                    "t0": a,
                    "t1": b,
                    "source": "shot_cut",
                }
            )

    units += [
        {
            "chunk_index": k,
            "manifest_shot": i,
            "start_frame": int(fa),
            "end_frame": int(fb),
            "t0": fa / fps,
            "t1": fb / fps,
            "source": "call",
        }
        for (k, i), (fa, fb) in merged.items()
        if fb > fa
    ]
    unsplit = sorted(k for k, n in split_segments.items() if n == 1 and chunks[k].n_shots > 1) if drop_unsplit else []
    units = [u for u in units if u["chunk_index"] not in unsplit]
    n_all = len(units)
    units = sorted((u for u in units if u["t1"] - u["t0"] >= min_sec), key=lambda u: (u["start_frame"], u["t0"]))
    shots = {(ch.chunk_index, sh.index): sh for ch in case.chunks for sh in ch.shots}
    for i, u in enumerate(units):
        sh = shots.get((u["chunk_index"], u["manifest_shot"]))
        u.update(
            {
                "unit": f"u{i:03d}",
                "order": i,
                "dur": float(u["t1"] - u["t0"]),
                "n_frames": int(u["end_frame"] - u["start_frame"]),
                "subjects": list(sh.subjects) if sh else [],
            }
        )
    return units, {"n_dropped": n_all - len(units), "unsplit_chunks": unsplit}

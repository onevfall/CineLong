"""Track 3.1 — Target preparation and media materialization for BGR and SBR.

- BGR (Background Recall): 480p muted H.264 clip pairs (earlier visit chunk A vs
  later return chunk B).
- SBR (Subject Recall): 4 largest-face JPEG frames per side selected from 12
  uniform candidate frames using InsightFace ``buffalo_l`` on CPU (or uniform
  fallback if ``--subject-pick uniform`` is requested).
- Reads ``benchmarks/cinelong_bench_30/targets/`` for ``bench30`` and
  ``benchmarks/cinelong_longer_15/targets/`` (``designed=true`` for headline +
  separate ``control`` tracking + ``within_horizon``/``beyond_horizon`` buckets)
  for ``longer15``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from string import Template
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.io import atomic_json, file_sha256, read_jsonl, stable_hash, write_jsonl
from ..common.manifest import Case, Chunk, Shot, load_recall_targets
from ..common.paths import ffmpeg_bin, resolve_model_path, scratch_dir
from ..common.timeline import ModelTimeline
from ..track1_deterministic import shot_cut

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
BOUNDARY_TOL = 0.5
MIN_SEG_SEC = 0.5
MIN_CLIP_SEC = 1.0
EDGE_TRIM = 0.1
SHORT_SIDE = 480
SUBJECT_FRAMES = 4
FACE_CANDIDATES = 12
MIN_FACE_PX = 20
DET_SCORE = 0.5

_CUT_PREFIX = re.compile(r"^At \d+:\d+(\.\d+)?, (the )?(scene|camera) cuts (back )?to ", re.I)
_DIALOGUE_RE = re.compile(r"\s*(<Subject \d+> \(S\d+\)[^<]*)?<d>.*?</d>", re.S)


def extract_target_meta(target: dict) -> dict:
    """Extract horizon / designed / control metadata uniformly across bench30 and longer15 targets."""
    nested = {}
    if isinstance(target.get("o70"), dict):
        nested.update(target["o70"])
    if isinstance(target.get("meta"), dict):
        nested.update(target["meta"])
    designed = target.get("designed", nested.get("designed", True))
    control = target.get("control", nested.get("control", False))
    bucket = target.get("bucket", nested.get("bucket"))
    gap = target.get("gap", nested.get("gap"))
    if gap is None and isinstance(target.get("a"), int) and isinstance(target.get("b"), int):
        gap = int(target["b"]) - int(target["a"]) - 1
    elif gap is None and isinstance(target.get("a"), dict) and isinstance(target.get("b"), dict):
        gap = int(target["b"]["chunk_index"]) - int(target["a"]["chunk_index"]) - 1
    return {
        "designed": bool(designed),
        "control": bool(control),
        "bucket": bucket,
        "gap": gap,
        "return_id": target.get("return_id", nested.get("return_id")),
    }


def split_chunk(ch: Chunk, t0: float, t1: float, cuts: Sequence[float]) -> dict:
    """Split a chunk span at inner detected cuts and assign each segment to its max-overlap scripted shot."""
    inner = sorted(float(x) for x in cuts if t0 + BOUNDARY_TOL < float(x) < t1 - BOUNDARY_TOL)
    starts = [min(max(t0 + sh.start_sec, t0), t1) for sh in ch.shots]
    spans = list(zip(starts, starts[1:] + [t1]))
    edges = [t0] + inner + [t1]
    segs: List[dict] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < MIN_SEG_SEC:
            continue
        ov = [max(0.0, min(b, e) - max(a, s)) for s, e in spans]
        if not ov or max(ov) <= 0:
            continue
        i = int(np.argmax(ov))
        segs.append(
            {
                "shot": ch.shots[i].index,
                "t0": round(a, 4),
                "t1": round(b, 4),
                "dur": round(b - a, 4),
                "purity": round(ov[i] / (b - a), 4),
                "source": "shot_cut",
            }
        )
    split_ok = ch.n_shots == 1 or len(inner) >= 1
    return {"cuts_local": [round(x - t0, 4) for x in inner], "split": split_ok, "segments": segs if split_ok else []}


def _clean_shot_text(sh: Shot) -> str:
    return _DIALOGUE_RE.sub("", _CUT_PREFIX.sub("", (sh.text or "").strip())).strip()


def _subjects_block(*chunks: Chunk) -> str:
    merged: Dict[int, str] = {}
    for ch in chunks:
        for k, v in ch.subjects.items():
            merged.setdefault(int(k), v)
    return "\n".join(f"<Subject {k}>: {v}" for k, v in sorted(merged.items()))


def _trim_span(seg: dict, edge_trim: float = EDGE_TRIM) -> Tuple[float, float]:
    a, b = float(seg["t0"]), float(seg["t1"])
    if seg.get("source") == "shot_cut" and b - a > 2.0 * edge_trim + 0.8:
        a, b = a + edge_trim, b - edge_trim
    return a, b


def _scale_filter(short_side: int) -> str:
    return f"scale='if(gte(iw,ih),-2,{short_side})':'if(gte(iw,ih),{short_side},-2)'"


def _run_ffmpeg(cmd: List[str], label: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {label}: {res.stderr.strip()[:300]}")


def _make_video_or_frame(item: dict, out_root: Path, short_side: int, ffmpeg: Optional[str] = None) -> str:
    out = out_root / item["path"]
    if out.is_file() and out.stat().st_size > 0:
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp" + out.suffix)
    ff = ffmpeg or ffmpeg_bin()
    if item["kind"] == "video":
        cmd = [
            ff,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{item['t0']:.4f}",
            "-i",
            str(item["src"]),
            "-t",
            f"{item['t1'] - item['t0']:.4f}",
            "-an",
            "-vf",
            _scale_filter(short_side),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    else:
        cmd = [
            ff,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{item['t']:.4f}",
            "-i",
            str(item["src"]),
            "-frames:v",
            "1",
            "-vf",
            _scale_filter(short_side),
            "-q:v",
            "3",
            str(tmp),
        ]
    try:
        _run_ffmpeg(cmd, item["path"])
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Empty ffmpeg output for {item['path']}")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return "made"


# --------------------------------------------------------------------------- CPU InsightFace largest-face picker
_FACE_DET = None


def _init_face_worker(insightface_root: str, threads: int) -> None:
    global _FACE_DET
    import onnxruntime as ort

    class _LimitedSession(ort.InferenceSession):
        def __init__(self, path, sess_options=None, providers=None, **kw):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            super().__init__(path, sess_options=so, providers=providers or ["CPUExecutionProvider"], **kw)

    ort.InferenceSession = _LimitedSession
    from insightface.app import FaceAnalysis

    _FACE_DET = FaceAnalysis(
        name="buffalo_l",
        root=insightface_root,
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection"],
    )
    _FACE_DET.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=DET_SCORE)


def _largest_face_height(img_path: Path) -> float:
    import cv2

    img = cv2.imread(str(img_path))
    if img is None:
        return 0.0
    hs = [float(f.bbox[3] - f.bbox[1]) for f in _FACE_DET.get(img) if float(f.det_score) >= DET_SCORE]
    hs = [h for h in hs if h >= MIN_FACE_PX]
    return max(hs) if hs else 0.0


def _make_face_group(items: List[dict], out_root: Path, short_side: int) -> str:
    items = sorted(items, key=lambda x: (x["rank"], x["path"]))
    if all((out_root / it["path"]).is_file() and (out_root / it["path"]).stat().st_size > 0 for it in items):
        return "skip"
    it0 = items[0]
    a, b, n, nc = float(it0["t0"]), float(it0["t1"]), int(it0["n"]), int(it0["n_cand"])
    tmpdir = scratch_dir() / "track3_face" / f"{it0['group']}_{os.getpid()}"
    shutil.rmtree(tmpdir, ignore_errors=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        _run_ffmpeg(
            [
                ffmpeg_bin(),
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{a:.4f}",
                "-i",
                str(it0["src"]),
                "-t",
                f"{b - a:.4f}",
                "-vf",
                f"fps={nc / max(b - a, 0.1):.6f}:start_time=0,{_scale_filter(short_side)}",
                "-q:v",
                "3",
                str(tmpdir / "c%03d.jpg"),
            ],
            it0["path"],
        )
        cands = sorted(tmpdir.glob("c*.jpg"))[:nc]
        if not cands:
            raise RuntimeError(f"No candidate frames extracted for {it0['path']}")
        heights = [_largest_face_height(c) for c in cands]
        with_face = sorted((i for i, h in enumerate(heights) if h > 0), key=lambda i: -heights[i])[:n]
        chosen = set(with_face)
        rest = [i for i in range(len(cands)) if i not in chosen]
        while len(chosen) < min(n, len(cands)) and rest:
            pick = max(rest, key=lambda r: min((abs(r - c) for c in chosen), default=len(cands)))
            chosen.add(pick)
            rest.remove(pick)
        chosen_sorted = sorted(chosen)
        while len(chosen_sorted) < n:
            chosen_sorted.append(chosen_sorted[-1])

        dt = (b - a) / len(cands)
        sidecar = json.dumps(
            {
                "src": str(it0["src"]),
                "t0": a,
                "t1": b,
                "cand_t": [round(a + i * dt, 3) for i in range(len(cands))],
                "face_h": [round(h, 1) for h in heights],
                "chosen": chosen_sorted,
            }
        )
        for it in items:
            dst = out_root / it["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cands[chosen_sorted[it["rank"]]], dst)
            if it["rank"] == 0:
                dst.with_name(dst.name.replace("_face0_", "_face_")).with_suffix(".json").write_text(
                    sidecar, encoding="utf-8"
                )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return "made"


def _load_cached_cuts(track1_dir: Optional[Path], cid: str) -> Optional[List[float]]:
    if track1_dir is None:
        return None
    p = Path(track1_dir) / "shot_cut.case.jsonl"
    if not p.is_file():
        return None
    for row in read_jsonl(p):
        if row.get("case_id") == cid and isinstance(row.get("det_cuts_all"), list):
            return [float(x) for x in row["det_cuts_all"]]
    return None


def prepare_recall_requests(
    cases: List[Case],
    timelines: Dict[str, ModelTimeline],
    output_dir: Path,
    *,
    benchmark: str = "bench30",
    benchmark_root: Optional[str | Path] = None,
    tasks: Sequence[str] = ("bgr", "sbr"),
    track1_dir: Optional[Path] = None,
    subject_pick: str = "face",
    short_side: int = SHORT_SIDE,
    subject_frames: int = SUBJECT_FRAMES,
    face_candidates: int = FACE_CANDIDATES,
    workers: int = 8,
    face_workers: int = 4,
    face_threads: int = 2,
    models_dir: Optional[str | Path] = None,
) -> dict:
    """Build BGR and/or SBR requests and materialize all required clips and JPEG frames."""
    case_map = {c.case_id: c for c in cases}
    active_cases = set(timelines.keys())
    video_sha_by_case = {cid: file_sha256(tl.video, n=16) for cid, tl in timelines.items()}

    # Segment chunks only when SBR needs shot spans.
    seg_lookup: Dict[Tuple[str, int], dict] = {}
    if "sbr" in tasks:
        for cid, tl in timelines.items():
            case = case_map[cid]
            cuts = _load_cached_cuts(track1_dir, cid)
            if cuts is None:
                cuts = shot_cut.detect_cuts(tl.video)
            for ch in case.chunks:
                span = tl.chunk_span(ch.chunk_index)
                if span is None:
                    continue
                seg_lookup[(cid, ch.chunk_index)] = {
                    "video": str(tl.video),
                    "t0": span[0],
                    "t1": span[1],
                    **split_chunk(ch, span[0], span[1], cuts),
                }

    bgr_tmpl = (PROMPTS_DIR / "scene_return_v1.md").read_text(encoding="utf-8")
    sbr_tmpl = (PROMPTS_DIR / "subject_v2.md").read_text(encoding="utf-8")

    summary: dict = {"benchmark": benchmark, "tasks": {}}
    media_items: Dict[str, dict] = {}
    face_groups: Dict[str, Dict[str, dict]] = defaultdict(dict)

    # ------------------------------------------------------------------ BGR
    if "bgr" in tasks:
        raw_targets = load_recall_targets("bgr", benchmark=benchmark, benchmark_root=benchmark_root)
        targets = [t for t in raw_targets if t["case_id"] in active_cases and extract_target_meta(t)["designed"]]
        bgr_reqs: List[dict] = []
        skipped: List[dict] = []
        for t in targets:
            cid = t["case_id"]
            case = case_map[cid]
            tl = timelines[cid]
            span_a = tl.chunk_span(int(t["a"]))
            span_b = tl.chunk_span(int(t["b"]))
            if span_a is None or span_b is None:
                skipped.append({"target_id": t["target_id"], "case_id": cid, "reason": "missing_chunk"})
                continue
            ch_a = next(c for c in case.chunks if c.chunk_index == int(t["a"]))
            ch_b = next(c for c in case.chunks if c.chunk_index == int(t["b"]))
            src_sha = video_sha_by_case[cid]
            ha = stable_hash(src_sha, f"{span_a[0]:.3f}", f"{span_a[1]:.3f}", short_side, n=10)
            hb = stable_hash(src_sha, f"{span_b[0]:.3f}", f"{span_b[1]:.3f}", short_side, n=10)
            clip_a = {
                "type": "media",
                "kind": "video",
                "path": f"media/bgr/{cid}/c{int(t['a']):02d}_{ha}.mp4",
                "src": str(tl.video),
                "t0": round(span_a[0], 4),
                "t1": round(span_a[1], 4),
            }
            clip_b = {
                "type": "media",
                "kind": "video",
                "path": f"media/bgr/{cid}/c{int(t['b']):02d}_{hb}.mp4",
                "src": str(tl.video),
                "t0": round(span_b[0], 4),
                "t1": round(span_b[1], 4),
            }
            media_items[clip_a["path"]] = clip_a
            media_items[clip_b["path"]] = clip_b
            desc = (
                f"Two videos: video A ({span_a[1] - span_a[0]:.1f} s, the earlier visit), "
                f"then video B ({span_b[1] - span_b[0]:.1f} s, the later return). Each may contain several shots."
            )
            prompt = Template(bgr_tmpl).substitute(
                location=t["location"],
                setting_a=ch_a.scene_setting,
                setting_b=ch_b.scene_setting,
                input_desc=desc,
            )
            tmeta = extract_target_meta(t)
            bgr_reqs.append(
                {
                    "request_id": f"bgr__{t['target_id']}",
                    "task": "bgr",
                    "target_id": t["target_id"],
                    "case_id": cid,
                    "prompt_version": "scene_return_v1",
                    "input_mode": "video",
                    "prompt": prompt,
                    "parts": [
                        {"type": "text", "text": "Video A (earlier visit):"},
                        clip_a,
                        {"type": "text", "text": "Video B (later return):"},
                        clip_b,
                    ],
                    "meta": {**tmeta, "a": int(t["a"]), "b": int(t["b"]), "location": t["location"]},
                }
            )
        write_jsonl(output_dir / "requests" / "bgr.jsonl", bgr_reqs)
        summary["tasks"]["bgr"] = {
            "n_targets": len(targets),
            "n_prepared": len(bgr_reqs),
            "n_skipped": len(skipped),
            "skipped": skipped,
        }

    # ------------------------------------------------------------------ SBR
    if "sbr" in tasks:
        raw_targets = load_recall_targets("sbr", benchmark=benchmark, benchmark_root=benchmark_root)
        targets = [t for t in raw_targets if t["case_id"] in active_cases and extract_target_meta(t)["designed"]]
        sbr_reqs: List[dict] = []
        skipped = []
        for t in targets:
            cid = t["case_id"]
            case = case_map[cid]
            ca_idx, cb_idx = int(t["a"]["chunk_index"]), int(t["b"]["chunk_index"])
            sa_idx, sb_idx = int(t["a"]["shot"]), int(t["b"]["shot"])
            ra = seg_lookup.get((cid, ca_idx))
            rb = seg_lookup.get((cid, cb_idx))
            if ra is None or rb is None or not ra["split"] or not rb["split"]:
                skipped.append({"target_id": t["target_id"], "case_id": cid, "reason": "unsplit_or_missing_chunk"})
                continue
            cands_a = [s for s in ra["segments"] if s["shot"] == sa_idx]
            cands_b = [s for s in rb["segments"] if s["shot"] == sb_idx]
            seg_a = max(cands_a, key=lambda s: s["dur"]) if cands_a else None
            seg_b = max(cands_b, key=lambda s: s["dur"]) if cands_b else None
            if seg_a is None or seg_b is None or min(seg_a["dur"], seg_b["dur"]) < MIN_CLIP_SEC:
                skipped.append({"target_id": t["target_id"], "case_id": cid, "reason": "shot_too_short_or_unlocated"})
                continue

            ch_a = next(c for c in case.chunks if c.chunk_index == ca_idx)
            ch_b = next(c for c in case.chunks if c.chunk_index == cb_idx)
            sh_a = next(s for s in ch_a.shots if s.index == sa_idx)
            sh_b = next(s for s in ch_b.shots if s.index == sb_idx)
            a0, a1 = _trim_span(seg_a)
            b0, b1 = _trim_span(seg_b)

            swap = int(stable_hash("swap", t["target_id"], n=8), 16) % 2 == 1
            side_a = (f"c{ca_idx:02d}_s{sa_idx}", ra["video"], a0, a1, ch_a, sh_a)
            side_b = (f"c{cb_idx:02d}_s{sb_idx}", rb["video"], b0, b1, ch_b, sh_b)
            first, second = (side_b, side_a) if swap else (side_a, side_b)

            parts: List[dict] = []
            src_sha = video_sha_by_case[cid]
            for label, side in (("A", first), ("B", second)):
                name, vid, s0, s1, _, _ = side
                if subject_pick == "uniform":
                    for i in range(subject_frames):
                        ts = s0 + (i + 0.5) * (s1 - s0) / subject_frames
                        h = stable_hash(src_sha, f"{ts:.3f}", short_side, "uniform", n=10)
                        item = {
                            "type": "media",
                            "kind": "image",
                            "path": f"media/sbr/{cid}/{name}_f{i}_{h}.jpg",
                            "src": vid,
                            "t": round(ts, 4),
                        }
                        media_items[item["path"]] = item
                        parts.append({"type": "text", "text": f"Clip {label}, frame {i + 1}/{subject_frames}:"})
                        parts.append(item)
                else:
                    g = stable_hash(
                        src_sha, f"{s0:.3f}", f"{s1:.3f}", short_side, subject_frames, face_candidates, "face", n=10
                    )
                    for i in range(subject_frames):
                        item = {
                            "type": "media",
                            "kind": "image",
                            "pick": "face",
                            "group": g,
                            "rank": i,
                            "n": subject_frames,
                            "n_cand": face_candidates,
                            "path": f"media/sbr/{cid}/{name}_face{i}_{g}.jpg",
                            "src": vid,
                            "t0": round(s0, 4),
                            "t1": round(s1, 4),
                        }
                        face_groups[g][item["path"]] = item
                        parts.append({"type": "text", "text": f"Clip {label}, frame {i + 1}/{subject_frames}:"})
                        parts.append(item)

            subj_k = str(t["subject"])
            input_desc = f"{subject_frames} frames from Clip A, then {subject_frames} frames from Clip B, each labelled."
            prompt = Template(sbr_tmpl).substitute(
                all_subjects=_subjects_block(first[4], second[4]),
                subject=subj_k,
                desc_a=first[4].subjects.get(subj_k, "(not described)"),
                desc_b=second[4].subjects.get(subj_k, "(not described)"),
                shot_a=_clean_shot_text(first[5]),
                shot_b=_clean_shot_text(second[5]),
                input_desc=input_desc,
            )
            tmeta = extract_target_meta(t)
            sbr_reqs.append(
                {
                    "request_id": f"sbr__{t['target_id']}",
                    "task": "sbr",
                    "target_id": t["target_id"],
                    "case_id": cid,
                    "prompt_version": "subject_v2",
                    "input_mode": "frames",
                    "prompt": prompt,
                    "parts": parts,
                    "meta": {
                        **tmeta,
                        "tier": t.get("tier"),
                        "swap": swap,
                        "absent": t.get("absent"),
                        "dur_a": round(seg_a["dur"], 3),
                        "dur_b": round(seg_b["dur"], 3),
                    },
                }
            )
        write_jsonl(output_dir / "requests" / "sbr.jsonl", sbr_reqs)
        summary["tasks"]["sbr"] = {
            "n_targets": len(targets),
            "n_targets_headline": sum(1 for t in targets if not extract_target_meta(t)["control"]),
            "n_targets_control": sum(1 for t in targets if extract_target_meta(t)["control"]),
            "n_prepared": len(sbr_reqs),
            "n_skipped": len(skipped),
            "skipped": skipped,
        }

    # Materialize video clips and uniform JPEG frames
    counts = {"made": 0, "skip": 0, "fail": 0}
    if media_items:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_make_video_or_frame, it, output_dir, short_side) for it in media_items.values()]
            for fut in as_completed(futs):
                try:
                    counts[fut.result()] += 1
                except Exception as exc:
                    counts["fail"] += 1
                    print(f"[track3/prep] media fail: {exc}", flush=True)

    # Materialize face-picked JPEG frames via CPU InsightFace buffalo_l
    face_counts = {"made": 0, "skip": 0, "fail": 0}
    if face_groups:
        todo_groups = [
            list(g.values())
            for g in face_groups.values()
            if not all((output_dir / p).is_file() and (output_dir / p).stat().st_size > 0 for p in g)
        ]
        face_counts["skip"] = len(face_groups) - len(todo_groups)
        if todo_groups:
            insightface_root = Path(resolve_model_path("insightface_root", models_dir=models_dir))
            if not insightface_root.exists():
                raise FileNotFoundError(
                    f"InsightFace buffalo_l root not found at {insightface_root}. "
                    f"Set CINELONG_EVAL_MODELS_DIR (or pass --subject-pick uniform)."
                )
            os.environ.setdefault("OMP_NUM_THREADS", str(face_threads))
            with ProcessPoolExecutor(
                max_workers=max(1, min(face_workers, len(todo_groups))),
                initializer=_init_face_worker,
                initargs=(str(insightface_root), face_threads),
            ) as ex:
                futs = [ex.submit(_make_face_group, grp, output_dir, short_side) for grp in todo_groups]
                for fut in as_completed(futs):
                    try:
                        face_counts[fut.result()] += 1
                    except Exception as exc:
                        face_counts["fail"] += 1
                        print(f"[track3/prep] face group fail: {exc}", flush=True)

    summary["media_counts"] = counts
    summary["face_group_counts"] = face_counts
    atomic_json(output_dir / "prep_summary.json", summary)
    return summary

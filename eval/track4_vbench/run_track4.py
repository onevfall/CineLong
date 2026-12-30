#!/usr/bin/env python3
"""Track 4 — Shot-level VBench quality evaluation (IQ, SBC, BGC).

Uses Track 1's detected shot units, slices shots via frame-exact lossless ffmpeg
(``-ss <t_k0 - 1us> -frames:v <n>``, preventing ffmpeg 7's duplicate first-frame
bug), and invokes an externally installed official VBench checkout or Python
package (zero vendored VBench/GPL code inside this repository).

Dimensions evaluated per shot:
  - ``imaging_quality`` (IQ): MUSIQ-SPAQ / 100 (unweighted mean over shots)
  - ``subject_consistency`` (SBC): DINO ViT-B/16 (frame-pair weighted over shots)
  - ``background_consistency`` (BGC): CLIP ViT-B/32 (frame-pair weighted over shots)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..common.io import atomic_json, fnum, read_jsonl, write_jsonl
from ..common.paths import ffmpeg_bin, ffprobe_bin, resolve_model_path, scratch_dir
from ..common.stats import bootstrap_ci
from ..common.timeline import ModelTimeline, load_benchmark_cases
from ..track1_deterministic import shot_cut

DIMS = ("imaging_quality", "subject_consistency", "background_consistency")
FRAME_WEIGHTED_DIMS = {"subject_consistency", "background_consistency"}
DIM_ALIASES = {
    "iq": "imaging_quality",
    "imaging_quality": "imaging_quality",
    "sbc": "subject_consistency",
    "subject_consistency": "subject_consistency",
    "bgc": "background_consistency",
    "background_consistency": "background_consistency",
}


def stage_case_stem(case_id: str) -> str:
    """VBench parses video stems before underscores, so remove underscores from staged names."""
    return case_id.replace("_", "")


def shot_stage_name(case_id: str, chunk_index: int, shot_order: int) -> str:
    return f"{stage_case_stem(case_id)}c{chunk_index:02d}s{shot_order:02d}-0"


def shot_unit_key(case_id: str, chunk_index: int, shot_order: int) -> str:
    return f"{case_id}#c{chunk_index:02d}s{shot_order:02d}"


# --------------------------------------------------------------------------- frame-exact ffmpeg shot slicing
def probe_video_timing(src: Path, ffprobe: Optional[str] = None) -> dict:
    """Return exact rational timing facts: ``fps``, ``offset``, and ``n_frames``."""
    cmd = [
        ffprobe or ffprobe_bin(),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=r_frame_rate,time_base,start_pts,nb_read_packets:format=start_time",
        "-of",
        "json",
        str(src),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    fps = Fraction(stream["r_frame_rate"])
    tb = Fraction(stream["time_base"])
    st = Fraction(int(stream.get("start_pts") or 0)) * tb
    fst = Fraction(Decimal(str((data.get("format") or {}).get("start_time") or "0")))
    return {
        "fps": fps,
        "offset": st - fst,
        "n_frames": int(stream["nb_read_packets"]),
        "fps_float": float(fps),
    }


def _cli_time_fraction(x: float) -> Fraction:
    return Fraction(int(Decimal(f"{x:.4f}") * 1_000_000), 1_000_000)


def compute_paper_frames(t0: float, dur: float, timing: dict) -> Tuple[List[int], float]:
    """Select exact source frame indices for ``[t0, t0 + dur)`` without ffmpeg 7 first-frame duplication.

    Returns ``(frame_indices, delta0)`` where ``k0`` is the first source frame with
    ``pts >= t0``, ``delta0 = (pts_k0 - t0) * fps``, and no duplicate first frame is inserted.
    """
    fps: Fraction = timing["fps"]
    off: Fraction = timing["offset"]
    n_total: int = int(timing["n_frames"])
    ss = _cli_time_fraction(t0)
    dur_f = _cli_time_fraction(dur)
    k0 = max(0, math.ceil((ss - off) * fps))
    delta0 = (off + Fraction(k0) / fps - ss) * fps
    s0 = 1 if delta0 > Fraction(1, 2) else 0
    s_end = math.ceil(dur_f * fps)
    frames = [k for k in range(k0, k0 + max(0, s_end - s0)) if k < n_total]
    return frames, float(delta0)


def frame_exact_ffmpeg_args(
    src: Path,
    dst: Path,
    t0: float,
    dur: float,
    timing: dict,
    ffmpeg: Optional[str] = None,
    *,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> Tuple[List[str], List[int]]:
    """Build lossless frame-exact ffmpeg slicing command ``-ss <t_k0 - 1us> -frames:v <n>``.

    When exact integer ``start_frame`` and ``end_frame`` are supplied (preferred;
    propagated directly from ``ModelTimeline`` and shot cut frame indices), slices
    ``[start_frame, end_frame)`` with zero floating-point rounding drift.
    """
    if start_frame is not None and end_frame is not None:
        n_total = int(timing["n_frames"])
        lo = max(0, int(start_frame))
        hi = min(n_total, int(end_frame))
        want = list(range(lo, hi))
    else:
        want, _ = compute_paper_frames(t0, dur, timing)
    if not want:
        raise ValueError(
            f"Empty frame range for {src} start_frame={start_frame} end_frame={end_frame} "
            f"t0={t0:.4f} dur={dur:.4f}"
        )
    t_k0 = timing["offset"] + Fraction(want[0]) / timing["fps"]
    ss_us = max(0, math.floor(t_k0 * 1_000_000) - 1)
    cmd = [
        ffmpeg or ffmpeg_bin(),
        "-nostdin",
        "-y",
        "-ss",
        f"{ss_us / 1e6:.6f}",
        "-i",
        str(src),
        "-frames:v",
        str(len(want)),
        "-an",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-preset",
        "ultrafast",
        str(dst),
    ]
    return cmd, want


def framemd5(video: Path, ffmpeg: Optional[str] = None) -> List[str]:
    out = subprocess.run(
        [ffmpeg or ffmpeg_bin(), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-f", "framemd5", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [ln.rsplit(",", 1)[-1].strip() for ln in out.splitlines() if ln and not ln.startswith("#")]


def stage_shot_clips(
    timelines: Dict[str, ModelTimeline],
    units_by_case: Dict[str, List[dict]],
    stage_dir: Path,
    *,
    verify_md5: bool = False,
    force: bool = False,
) -> Dict[str, dict]:
    """Slice all detected shot units into lossless MP4s using frame-exact ffmpeg commands."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, dict] = {}
    for cid, units in units_by_case.items():
        src = timelines[cid].video
        timing = probe_video_timing(src)
        src_md5 = framemd5(src) if verify_md5 else None
        for u in units:
            stem = shot_stage_name(cid, u["chunk_index"], u["order"])
            out_mp4 = stage_dir / f"{stem}.mp4"
            cmd, want = frame_exact_ffmpeg_args(
                src,
                out_mp4.with_suffix(".tmp.mp4"),
                u["t0"],
                u["dur"],
                timing,
                start_frame=u.get("start_frame"),
                end_frame=u.get("end_frame"),
            )
            if force and out_mp4.exists():
                out_mp4.unlink()
            if not out_mp4.exists():
                tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
                subprocess.run(cmd, check=True, capture_output=True)
                tmp_mp4.replace(out_mp4)
            if verify_md5 and src_md5 is not None:
                got_md5 = framemd5(out_mp4)
                expected_md5 = [src_md5[k] for k in want]
                if got_md5 != expected_md5:
                    raise RuntimeError(f"Frame MD5 mismatch on staged shot {stem} ({len(got_md5)} vs {len(expected_md5)})")
            meta[stem] = {
                "case_id": cid,
                "unit": u["unit"],
                "chunk_index": u["chunk_index"],
                "shot_order": u["order"],
                "manifest_shot": u["manifest_shot"],
                "t0": round(float(u["t0"]), 4),
                "t1": round(float(u["t1"]), 4),
                "dur": round(float(u["dur"]), 4),
                "n_frames": len(want),
                "fps": round(timing["fps_float"], 4),
                "source": u["source"],
            }
    return meta


# --------------------------------------------------------------------------- external VBench invocation
def _import_external_vbench(vbench_dir: Optional[str | Path], models_dir: Optional[str | Path]):
    """Load externally installed official ``vbench`` package (never vendored here)."""
    vbench_cache = Path(resolve_model_path("vbench_cache", models_dir=models_dir))
    torch_home = Path(resolve_model_path("torch_home", models_dir=models_dir))
    os.environ.setdefault("VBENCH_CACHE_DIR", str(vbench_cache))
    os.environ.setdefault("TORCH_HOME", str(torch_home))

    # Optional dreamsim stub when running default DINO/CLIP extractors.
    if "dreamsim" not in sys.modules:
        try:
            __import__("dreamsim")
        except ImportError:
            stub = types.ModuleType("dreamsim")

            def _missing(*_a, **_k):
                raise RuntimeError("dreamsim is not installed; default DINO/CLIP extractors do not require it.")

            stub.dreamsim = _missing
            sys.modules["dreamsim"] = stub

    repo_path = vbench_dir or os.environ.get("VBENCH_REPO")
    if repo_path:
        rp = Path(repo_path).expanduser().resolve()
        if not rp.is_dir():
            raise FileNotFoundError(f"--vbench-dir does not exist: {rp}. Run eval/track4_vbench/install_vbench.sh first.")
        if str(rp) not in sys.path:
            sys.path.insert(0, str(rp))

    try:
        import vbench
        from vbench import VBench
    except ImportError as exc:
        raise ImportError(
            "Official VBench is not installed or --vbench-dir was not provided. "
            "Install it externally with: bash eval/track4_vbench/install_vbench.sh ./external/VBench"
        ) from exc

    full_info = Path(vbench.__file__).resolve().parent / "VBench_full_info.json"
    return VBench, full_info


def _parse_vbench_dim_results(dim_result, stem2key: Dict[str, str], dim: str) -> Dict[str, float]:
    rows = None
    for el in (dim_result if isinstance(dim_result, list) else [dim_result]):
        if isinstance(el, list) and el and isinstance(el[0], dict) and "video_results" in el[0]:
            rows = el
            break
    if rows is None:
        return {}
    acc: Dict[str, List[float]] = {}
    for row in rows:
        path_str = row.get("video_path")
        val = row.get("video_results")
        if path_str is None or not isinstance(val, (int, float)):
            continue
        parts = re.split(r"[/.]", str(path_str))
        hit = next((stem2key[x] for x in parts if x in stem2key), None)
        if hit is None:
            continue
        acc.setdefault(hit, []).append(float(val))
    scale = 0.01 if dim == "imaging_quality" else 1.0
    return {k: scale * sum(vs) / len(vs) for k, vs in acc.items()}


def aggregate_shot_rows_to_cases(shot_rows: List[dict], dims: Sequence[str]) -> List[dict]:
    """Compute case-level VBench scores: frame-pair weighted for SBC/BGC, unweighted mean for IQ."""
    by_case: Dict[str, List[dict]] = {}
    for row in shot_rows:
        by_case.setdefault(row["case_id"], []).append(row)

    case_rows: List[dict] = []
    for cid in sorted(by_case):
        rows = by_case[cid]
        entry: dict = {"case_id": cid, "n_shots": len(rows)}
        for dim in dims:
            valid = [(float(r[dim]), int(r.get("n_frames") or 0)) for r in rows if isinstance(r.get(dim), (int, float))]
            if not valid:
                entry[dim] = None
                continue
            unweighted = sum(v for v, _ in valid) / len(valid)
            if dim in FRAME_WEIGHTED_DIMS:
                weights = [max(0, nf - 1) for _, nf in valid]
                total_w = sum(weights)
                entry[f"{dim}_shotmean"] = fnum(unweighted, 5)
                entry[dim] = fnum(sum(v * w for (v, _), w in zip(valid, weights)) / total_w, 5) if total_w > 0 else fnum(unweighted, 5)
            else:
                entry[dim] = fnum(unweighted, 5)
        entry["iq"] = entry.get("imaging_quality")
        entry["sbc"] = entry.get("subject_consistency")
        entry["bgc"] = entry.get("background_consistency")
        case_rows.append(entry)
    return case_rows


def _load_cached_cuts(track1_dir: Optional[Path], cid: str) -> Tuple[Optional[List[float]], Optional[List[int]]]:
    if track1_dir is None:
        return None, None
    p = Path(track1_dir) / "shot_cut.case.jsonl"
    if not p.is_file():
        return None, None
    for row in read_jsonl(p):
        if row.get("case_id") == cid and isinstance(row.get("det_cuts_all"), list):
            cuts = [float(x) for x in row["det_cuts_all"]]
            raw_frames = row.get("det_cut_frames_all")
            frames = [int(x) for x in raw_frames] if isinstance(raw_frames, list) else None
            return cuts, frames
    return None, None


def create_stage_dir(scratch_parent: Optional[str | Path]) -> Path:
    """Create a unique temporary staging directory inside ``scratch_parent`` (never deleting the parent)."""
    base = Path(scratch_parent) if scratch_parent else scratch_dir()
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"vbench_shots_{os.getpid()}_", dir=str(base)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CineLong Track 4 — VBench Shot-Level Quality (IQ, SBC, BGC)")
    ap.add_argument("--rollout-dir", required=True, help="Directory holding <case_id>/rollout.json + rollout.mp4")
    ap.add_argument("--benchmark", default="bench30", choices=("bench30", "longer15"))
    ap.add_argument("--benchmark-dir", default=None, help="Optional override path to benchmark directory")
    ap.add_argument("--output-dir", required=True, help="Output directory for Track 4 artifacts")
    ap.add_argument("--track1-dir", default=None, help="Optional Track 1 output dir holding shot_cut.case.jsonl")
    ap.add_argument("--vbench-dir", default=None, help="Path to externally installed VBench repo (or set $VBENCH_REPO)")
    ap.add_argument("--models-dir", default=None, help="Override CINELONG_EVAL_MODELS_DIR")
    ap.add_argument("--cases", nargs="*", default=None, help="Optional subset of case IDs")
    ap.add_argument(
        "--dims",
        nargs="+",
        default=list(DIMS),
        help="Dimensions to evaluate: imaging_quality (iq), subject_consistency (sbc), background_consistency (bgc)",
    )
    ap.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    ap.add_argument("--scratch-dir", default=None, help="Temporary directory for lossless shot slices")
    ap.add_argument("--verify-frames", action="store_true", help="Verify rollout video frame count against rollout.json")
    ap.add_argument("--verify-framemd5", action="store_true", help="Verify lossless frame MD5 parity on every sliced shot")
    ap.add_argument("--keep-scratch", action="store_true", help="Keep sliced lossless shot clips after finishing")
    args = ap.parse_args(argv)

    dims: List[str] = []
    for raw in args.dims:
        for tok in str(raw).split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if tok not in DIM_ALIASES:
                raise ValueError(f"Unknown VBench dimension {tok!r}; choices: {sorted(DIM_ALIASES)}")
            d = DIM_ALIASES[tok]
            if d not in dims:
                dims.append(d)

    case_filter: Optional[List[str]] = None
    if args.cases:
        case_filter = [t.strip() for item in args.cases for t in str(item).split(",") if t.strip()]

    cases = load_benchmark_cases(args.benchmark, cases=case_filter, benchmark_root=args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    track1_path = Path(args.track1_dir) if args.track1_dir else None

    timelines: Dict[str, ModelTimeline] = {}
    units_by_case: Dict[str, List[dict]] = {}
    for c in cases:
        tl = ModelTimeline.load(args.rollout_dir, c, verify_frames=args.verify_frames)
        if tl is None:
            print(f"[track4] {c.case_id}: no rollout found, skipped", flush=True)
            continue
        timelines[c.case_id] = tl
        cuts, cut_frames = _load_cached_cuts(track1_path, c.case_id)
        if cuts is None:
            cuts, cut_frames = shot_cut.detect_cuts_and_frames(tl.video)
        units, _ = shot_cut.shot_units(c, tl, cuts, det_cut_frames=cut_frames)
        units_by_case[c.case_id] = units

    if not timelines:
        raise FileNotFoundError(f"No matching rollouts found under {args.rollout_dir}")

    stage_root = create_stage_dir(args.scratch_dir)
    shot_rows_map: Dict[str, dict] = {}
    try:
        t0 = time.time()
        shot_meta = stage_shot_clips(timelines, units_by_case, stage_root, verify_md5=args.verify_framemd5)
        print(f"[track4] staged {len(shot_meta)} frame-exact shot clips in {time.time() - t0:.1f}s -> {stage_root}", flush=True)

        import torch

        VBench, full_info = _import_external_vbench(args.vbench_dir, args.models_dir)
        stem2key = {
            stem: shot_unit_key(m["case_id"], m["chunk_index"], m["shot_order"]) for stem, m in shot_meta.items()
        }
        key2meta = {
            shot_unit_key(m["case_id"], m["chunk_index"], m["shot_order"]): m for m in shot_meta.values()
        }

        shot_rows_map = {
            k: {"shot_uid": k, **m} for k, m in key2meta.items()
        }
        work_dir = out_dir / "_vbench_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        runner = VBench(torch.device(args.device), str(full_info), str(work_dir))

        for dim in dims:
            t_dim = time.time()
            run_name = f"vbench_{dim}"
            runner.evaluate(
                videos_path=str(stage_root),
                name=run_name,
                dimension_list=[dim],
                local=True,
                mode="custom_input",
            )
            res = json.loads((work_dir / f"{run_name}_eval_results.json").read_text(encoding="utf-8"))
            per_shot = _parse_vbench_dim_results(res[dim], stem2key, dim)
            for uid, score in per_shot.items():
                if uid in shot_rows_map:
                    shot_rows_map[uid][dim] = round(float(score), 5)
            print(f"[track4] {dim}: scored {len(per_shot)} shots in {time.time() - t_dim:.1f}s", flush=True)
    finally:
        if not args.keep_scratch:
            shutil.rmtree(stage_root, ignore_errors=True)

    shot_rows = [shot_rows_map[k] for k in sorted(shot_rows_map)]
    case_rows = aggregate_shot_rows_to_cases(shot_rows, dims)
    write_jsonl(out_dir / "vbench.shot.jsonl", shot_rows)
    write_jsonl(out_dir / "vbench.case.jsonl", case_rows)

    csv_cols = ["case_id", "n_shots", "iq", "sbc", "bgc"]
    csv_path = out_dir / "track4_per_case.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(case_rows)

    metrics_summary: dict = {}
    for col in ("iq", "sbc", "bgc"):
        vals = [r[col] for r in case_rows if isinstance(r.get(col), (int, float))]
        mean_v, lo, hi = bootstrap_ci(vals, metric=col, pair_id=f"track4:{args.benchmark}")
        metrics_summary[col] = {
            "mean": fnum(mean_v),
            "ci95_lo": fnum(lo),
            "ci95_hi": fnum(hi),
            "n_cases": len(vals),
            "n_total": len(case_rows),
        }

    summary = {
        "track": "track4_vbench",
        "benchmark": args.benchmark,
        "dims": dims,
        "n_cases": len(case_rows),
        "n_shots": len(shot_rows),
        "metrics": metrics_summary,
        "per_case_csv": str(csv_path),
    }
    atomic_json(out_dir / "track4_summary.json", summary)
    print(f"[track4] summary written to {out_dir / 'track4_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

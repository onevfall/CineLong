#!/usr/bin/env python3
"""Track 1 CLI — Deterministic GPU/CPU Metrics (Cut F1, SPR, CLIP, LSE-C, VC).

Example:
  python -m eval.track1_deterministic.run_track1 \\
      --rollout-dir /path/to/rollouts \\
      --benchmark bench30 \\
      --output-dir /path/to/eval_out/track1 \\
      --metrics cut_f1,spr,clip,lse_c,vc \\
      --device cuda
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..common.io import atomic_json, fnum, read_jsonl, write_jsonl
from ..common.media import extract_audio
from ..common.stats import bootstrap_ci
from ..common.timeline import ModelTimeline, load_benchmark_cases
from . import asr_and_spr, clip_score, lse_c, shot_cut, voice_consistency

ALL_METRICS = ("cut_f1", "spr", "clip", "lse_c", "vc")
_METRIC_ALIASES = {"sr": "spr"}


def _parse_list(raw: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw:
        return None
    out: List[str] = []
    for item in raw:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(tok)
    return out or None


def _resolve_metrics(raw: Optional[Sequence[str]]) -> List[str]:
    parsed = _parse_list(raw) or list(ALL_METRICS)
    if "all" in parsed:
        return list(ALL_METRICS)
    parsed = [_METRIC_ALIASES.get(m, m) for m in parsed]
    unknown = [m for m in parsed if m not in ALL_METRICS]
    if unknown:
        raise ValueError(f"Unknown Track 1 metric(s): {unknown}; valid choices: {list(ALL_METRICS)}")
    return list(dict.fromkeys(parsed))


def _write_summary(out_dir: Path, case_ids: List[str], metrics_ran: List[str], benchmark: str) -> dict:
    per_case: Dict[str, dict] = {cid: {"case_id": cid} for cid in case_ids}
    col_sources = [
        ("shot_cut.case.jsonl", [("cut_f1", "cut_f1"), ("cut_f1@1.0", "cut_f1@1.0")]),
        ("spr.case.jsonl", [("spr", "spr"), ("recall_mean", "spr_chunk_mean")]),
        ("clip.case.jsonl", [("clip_score", "clip_score")]),
        ("lse_c.case.jsonl", [("lse_c", "lse_c"), ("lse_d", "lse_d"), ("lse_c_best", "lse_c_best")]),
        ("vc.case.jsonl", [("vc", "vc")]),
    ]
    all_cols = ["case_id"]
    for filename, mapping in col_sources:
        rows = read_jsonl(out_dir / filename)
        if not rows:
            continue
        by_case = {r["case_id"]: r for r in rows}
        for src_col, dst_col in mapping:
            if dst_col not in all_cols:
                all_cols.append(dst_col)
            for cid in case_ids:
                if cid in by_case:
                    per_case[cid][dst_col] = by_case[cid].get(src_col)

    csv_path = out_dir / "track1_per_case.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=all_cols)
        wr.writeheader()
        for cid in case_ids:
            wr.writerow(per_case[cid])

    summary_metrics: dict = {}
    for col in all_cols:
        if col == "case_id":
            continue
        vals = [per_case[cid][col] for cid in case_ids if isinstance(per_case[cid].get(col), (int, float))]
        mean_v, lo, hi = bootstrap_ci(vals, metric=col, pair_id=f"track1:{benchmark}")
        summary_metrics[col] = {
            "mean": fnum(mean_v),
            "ci95_lo": fnum(lo),
            "ci95_hi": fnum(hi),
            "n_cases": len(vals),
            "n_total": len(case_ids),
        }

    summary = {
        "track": "track1_deterministic",
        "benchmark": benchmark,
        "metrics_ran": metrics_ran,
        "n_cases_found": len(case_ids),
        "metrics": summary_metrics,
        "per_case_csv": str(csv_path),
    }
    atomic_json(out_dir / "track1_summary.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CineLong Track 1 deterministic evaluation (Cut F1, SPR, CLIP, LSE-C, VC)")
    ap.add_argument("--rollout-dir", required=True, help="Directory holding <case_id>/rollout.json + rollout.mp4")
    ap.add_argument("--benchmark", default="bench30", choices=("bench30", "longer15"))
    ap.add_argument("--benchmark-dir", default=None, help="Optional override path to benchmark directory")
    ap.add_argument("--output-dir", required=True, help="Output directory for Track 1 JSONL/CSV/JSON artifacts")
    ap.add_argument("--cases", nargs="*", default=None, help="Optional subset of case IDs (comma or space separated)")
    ap.add_argument(
        "--metrics",
        nargs="+",
        default=["all"],
        help="Metrics to run: cut_f1, spr, clip, lse_c, vc, or all (comma or space separated)",
    )
    ap.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    ap.add_argument(
        "--whisper-model",
        default="whisper-large-v3-turbo",
        help="Whisper model key/path (whisper-large-v3-turbo or whisper-large-v3)",
    )
    ap.add_argument("--default-lang", default="en", help="Fallback Whisper language when dialogue tags omit lang (default: en)")
    ap.add_argument(
        "--no-dialogue-separation",
        action="store_true",
        help="Skip TIGER-DnR dialogue stem separation for VC and run CAM++ on raw mix audio",
    )
    ap.add_argument("--models-dir", default=None, help="Override CINELONG_EVAL_MODELS_DIR")
    ap.add_argument("--verify-frames", action="store_true", help="Strictly verify ffprobe frame counts against rollout.json")
    ap.add_argument("--resume", action="store_true", help="Skip cases already present in output JSONL files")
    args = ap.parse_args(argv)

    metrics = _resolve_metrics(args.metrics)
    case_filter = _parse_list(args.cases)
    cases = load_benchmark_cases(args.benchmark, cases=case_filter, benchmark_root=args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timelines: Dict[str, ModelTimeline] = {}
    case_map = {c.case_id: c for c in cases}
    for c in cases:
        tl = ModelTimeline.load(args.rollout_dir, c, verify_frames=args.verify_frames)
        if tl is None:
            print(f"[track1] {c.case_id}: no rollout found in {args.rollout_dir}, skipped", flush=True)
            continue
        timelines[c.case_id] = tl

    if not timelines:
        raise FileNotFoundError(f"No matching rollouts found under {args.rollout_dir}")

    print(f"[track1] benchmark={args.benchmark} cases={len(timelines)} metrics={metrics} device={args.device}", flush=True)

    cuts_cache: Dict[str, List[float]] = {}

    def _get_cuts(cid: str) -> List[float]:
        if cid not in cuts_cache:
            existing = {r["case_id"]: r for r in read_jsonl(out_dir / "shot_cut.case.jsonl")}
            if cid in existing and isinstance(existing[cid].get("det_cuts_all"), list):
                cuts_cache[cid] = [float(x) for x in existing[cid]["det_cuts_all"]]
            else:
                cuts_cache[cid] = shot_cut.detect_cuts(timelines[cid].video)
        return cuts_cache[cid]

    # 1. Cut F1 (also produces cached shot cuts for LSE-C, VC, Track 3, Track 4)
    if "cut_f1" in metrics or any(m in metrics for m in ("lse_c", "vc")):
        existing_cases = {r["case_id"] for r in read_jsonl(out_dir / "shot_cut.case.jsonl")} if args.resume else set()
        keep_chunk = [r for r in read_jsonl(out_dir / "shot_cut.chunk.jsonl") if r["case_id"] in existing_cases]
        keep_bnd = [r for r in read_jsonl(out_dir / "shot_cut.boundary.jsonl") if r["case_id"] in existing_cases]
        keep_case = [r for r in read_jsonl(out_dir / "shot_cut.case.jsonl") if r["case_id"] in existing_cases]
        t0 = time.time()
        for cid, tl in timelines.items():
            if cid in existing_cases:
                continue
            cuts, cut_frames = shot_cut.detect_cuts_and_frames(tl.video)
            cuts_cache[cid] = cuts
            ch_r, b_r, c_r = shot_cut.evaluate_case(case_map[cid], tl, cuts, det_cut_frames=cut_frames)
            keep_chunk.extend(ch_r)
            keep_bnd.extend(b_r)
            keep_case.append(c_r)
        write_jsonl(out_dir / "shot_cut.chunk.jsonl", keep_chunk)
        write_jsonl(out_dir / "shot_cut.boundary.jsonl", keep_bnd)
        write_jsonl(out_dir / "shot_cut.case.jsonl", keep_case)
        print(f"[track1] cut_f1 done in {time.time() - t0:.1f}s ({len(keep_case)} cases)", flush=True)

    # 2. Whisper ASR + Speech Recall (ASR also feeds VC)
    asr_rows_all: List[dict] = []
    if "spr" in metrics or "vc" in metrics:
        existing_cases = {r["case_id"] for r in read_jsonl(out_dir / "asr.case.jsonl")} if args.resume else set()
        keep_chunk = [r for r in read_jsonl(out_dir / "asr.chunk.jsonl") if r["case_id"] in existing_cases]
        keep_case = [r for r in read_jsonl(out_dir / "asr.case.jsonl") if r["case_id"] in existing_cases]
        todo = [cid for cid in timelines if cid not in existing_cases]
        if todo:
            t0 = time.time()
            asr_model = asr_and_spr.WhisperASR(
                device=args.device, whisper_model=args.whisper_model, models_dir=args.models_dir
            )
            for cid in todo:
                ch_r, c_r = asr_and_spr.evaluate_asr_case(
                    case_map[cid], timelines[cid], asr_model, default_lang=args.default_lang
                )
                keep_chunk.extend(ch_r)
                keep_case.append(c_r)
            write_jsonl(out_dir / "asr.chunk.jsonl", keep_chunk)
            write_jsonl(out_dir / "asr.case.jsonl", keep_case)
            print(f"[track1] asr done in {time.time() - t0:.1f}s ({len(keep_case)} cases)", flush=True)
        asr_rows_all = keep_chunk

    if "spr" in metrics:
        spr_chunks, spr_cases = [], []
        for cid in timelines:
            ch_r, c_r = asr_and_spr.evaluate_spr_case(
                case_map[cid], [r for r in asr_rows_all if r["case_id"] == cid], default_lang=args.default_lang
            )
            spr_chunks.extend(ch_r)
            spr_cases.append(c_r)
        write_jsonl(out_dir / "spr.chunk.jsonl", spr_chunks)
        write_jsonl(out_dir / "spr.case.jsonl", spr_cases)
        print(f"[track1] SPR done ({len(spr_cases)} cases)", flush=True)

    # 3. CLIP Score
    if "clip" in metrics:
        existing_cases = {r["case_id"] for r in read_jsonl(out_dir / "clip.case.jsonl")} if args.resume else set()
        keep_unit = [r for r in read_jsonl(out_dir / "clip.unit.jsonl") if r["case_id"] in existing_cases]
        keep_case = [r for r in read_jsonl(out_dir / "clip.case.jsonl") if r["case_id"] in existing_cases]
        todo = [cid for cid in timelines if cid not in existing_cases]
        if todo:
            t0 = time.time()
            scorer = clip_score.CLIPScorer(device=args.device, models_dir=args.models_dir)
            for cid in todo:
                u_r, c_r = clip_score.evaluate_clip_case(case_map[cid], timelines[cid], scorer)
                keep_unit.extend(u_r)
                keep_case.append(c_r)
            write_jsonl(out_dir / "clip.unit.jsonl", keep_unit)
            write_jsonl(out_dir / "clip.case.jsonl", keep_case)
            print(f"[track1] clip done in {time.time() - t0:.1f}s ({len(keep_case)} cases)", flush=True)

    # 4. SyncNet LSE-C
    if "lse_c" in metrics:
        existing_cases = {r["case_id"] for r in read_jsonl(out_dir / "lse_c.case.jsonl")} if args.resume else set()
        keep_track = [r for r in read_jsonl(out_dir / "lse_c.track.jsonl") if r["case_id"] in existing_cases]
        keep_case = [r for r in read_jsonl(out_dir / "lse_c.case.jsonl") if r["case_id"] in existing_cases]
        todo = [cid for cid in timelines if cid not in existing_cases]
        if todo:
            t0 = time.time()
            sn = lse_c.SyncNetLSE(device=args.device, models_dir=args.models_dir)
            for cid in todo:
                t_r, c_r = lse_c.evaluate_lse_c_case(case_map[cid], timelines[cid], sn, _get_cuts(cid))
                keep_track.extend(t_r)
                keep_case.append(c_r)
            write_jsonl(out_dir / "lse_c.track.jsonl", keep_track)
            write_jsonl(out_dir / "lse_c.case.jsonl", keep_case)
            print(f"[track1] lse_c done in {time.time() - t0:.1f}s ({len(keep_case)} cases)", flush=True)

    # 5. Voice Consistency (TIGER-DnR + monotonic DP + CAM++)
    if "vc" in metrics:
        existing_cases = {r["case_id"] for r in read_jsonl(out_dir / "vc.case.jsonl")} if args.resume else set()
        keep_pair = [r for r in read_jsonl(out_dir / "vc.pair.jsonl") if r["case_id"] in existing_cases]
        keep_case = [r for r in read_jsonl(out_dir / "vc.case.jsonl") if r["case_id"] in existing_cases]
        todo = [cid for cid in timelines if cid not in existing_cases]
        if todo:
            t0 = time.time()
            stems = None
            if args.no_dialogue_separation:
                audio_fn = extract_audio
            else:
                stems = voice_consistency.DialogueStems(device=args.device, models_dir=args.models_dir)
                for cid in todo:
                    stems(timelines[cid].video)
                stems.free()
                audio_fn = stems
            cam = voice_consistency.CamPlusPlus(device=args.device, models_dir=args.models_dir)
            for cid in todo:
                p_r, c_r = voice_consistency.evaluate_voice_case(
                    case_map[cid],
                    timelines[cid],
                    [r for r in asr_rows_all if r["case_id"] == cid],
                    cam,
                    _get_cuts(cid),
                    audio_fn=audio_fn,
                )
                keep_pair.extend(p_r)
                keep_case.append(c_r)
            write_jsonl(out_dir / "vc.pair.jsonl", keep_pair)
            write_jsonl(out_dir / "vc.case.jsonl", keep_case)
            print(f"[track1] vc done in {time.time() - t0:.1f}s ({len(keep_case)} cases)", flush=True)

    summary = _write_summary(out_dir, sorted(timelines), metrics, args.benchmark)
    print(f"[track1] summary written to {out_dir / 'track1_summary.json'}", flush=True)
    for k, v in summary["metrics"].items():
        print(f"  {k:16s}: {v['mean']}  95% CI [{v['ci95_lo']}, {v['ci95_hi']}]  (n={v['n_cases']}/{v['n_total']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

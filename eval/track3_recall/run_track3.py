#!/usr/bin/env python3
"""Track 3 CLI — Background Recall (BGR) & Subject Recall (SBR).

Supports ``--tasks bgr,sbr`` and ``--dry-run-prep`` (prepares 480p clips and
largest-face JPEG frames and reports exact target counts with zero API calls).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..common.io import atomic_json
from ..common.timeline import ModelTimeline, load_benchmark_cases
from ..common.vlm_client import add_vlm_args, client_from_args
from . import prep_targets, score_recall


def _parse_list(raw: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw:
        return None
    out = [tok.strip() for item in raw for tok in str(item).split(",") if tok.strip()]
    return out or None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CineLong Track 3 — Background Recall (BGR) & Subject Recall (SBR)")
    ap.add_argument("--rollout-dir", required=True, help="Directory holding <case_id>/rollout.json + rollout.mp4")
    ap.add_argument("--benchmark", default="bench30", choices=("bench30", "longer15"))
    ap.add_argument("--benchmark-dir", default=None, help="Optional override path to benchmark directory")
    ap.add_argument("--output-dir", required=True, help="Output directory for Track 3 requests, media, and scores")
    ap.add_argument("--track1-dir", default=None, help="Optional Track 1 output dir holding shot_cut.case.jsonl")
    ap.add_argument("--cases", nargs="*", default=None, help="Optional subset of case IDs")
    ap.add_argument("--tasks", nargs="+", default=["bgr,sbr"], help="Tasks to run: bgr, sbr (comma or space separated)")
    ap.add_argument("--subject-pick", default="face", choices=("face", "uniform"), help="SBR frame selector (default: face)")
    ap.add_argument("--short-side", type=int, default=480, help="Short side resolution for prepared media (default: 480)")
    ap.add_argument("--repeats", type=int, default=1, help="Number of judge repeats per target (default: 1)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel media / API workers (default: 8)")
    ap.add_argument("--face-workers", type=int, default=4, help="Parallel CPU InsightFace workers (default: 4)")
    ap.add_argument("--face-threads", type=int, default=2, help="ONNX Runtime threads per face worker (default: 2)")
    ap.add_argument("--parse-retries", type=int, default=2, help="Parse/schema retries per target (default: 2)")
    ap.add_argument("--models-dir", default=None, help="Override CINELONG_EVAL_MODELS_DIR")
    ap.add_argument("--verify-frames", action="store_true", help="Verify video frame count against rollout.json")
    ap.add_argument(
        "--dry-run-prep",
        action="store_true",
        help="Prepare clips/frames and print target counts without making any VLM API calls",
    )
    add_vlm_args(ap)
    args = ap.parse_args(argv)

    tasks = _parse_list(args.tasks) or ["bgr", "sbr"]
    unknown = [t for t in tasks if t not in ("bgr", "sbr")]
    if unknown:
        raise ValueError(f"Unknown Track 3 task(s): {unknown}; valid choices: ['bgr', 'sbr']")

    cases = load_benchmark_cases(args.benchmark, cases=_parse_list(args.cases), benchmark_root=args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timelines: Dict[str, ModelTimeline] = {}
    for c in cases:
        tl = ModelTimeline.load(args.rollout_dir, c, verify_frames=args.verify_frames)
        if tl is None:
            print(f"[track3] {c.case_id}: no rollout found, skipped", flush=True)
            continue
        timelines[c.case_id] = tl

    if not timelines:
        raise FileNotFoundError(f"No matching rollouts found under {args.rollout_dir}")

    prep_summary = prep_targets.prepare_recall_requests(
        cases,
        timelines,
        out_dir,
        benchmark=args.benchmark,
        benchmark_root=args.benchmark_dir,
        tasks=tasks,
        track1_dir=Path(args.track1_dir) if args.track1_dir else None,
        subject_pick=args.subject_pick,
        short_side=args.short_side,
        workers=args.workers,
        face_workers=args.face_workers,
        face_threads=args.face_threads,
        models_dir=args.models_dir,
    )
    print(f"[track3] prep complete: {prep_summary['tasks']}", flush=True)

    if args.dry_run_prep:
        print("[track3] --dry-run-prep specified; skipping VLM scoring (0 API calls).", flush=True)
        return 0

    client = client_from_args(args)
    media_probe_res = None
    if args.check_media_delivery:
        media_probe_res = client.probe_media_delivery(prefer_video=("bgr" in tasks))
        print(f"[track3] media delivery probe OK: {media_probe_res}", flush=True)

    case_ids = sorted(timelines)
    per_case: Dict[str, dict] = {cid: {"case_id": cid} for cid in case_ids}
    task_summaries: dict = {}

    for task in tasks:
        _, case_scores, tsum = score_recall.score_task(
            task,
            out_dir,
            client,
            benchmark=args.benchmark,
            repeats=args.repeats,
            workers=args.workers,
            parse_retries=args.parse_retries,
            prep_task_summary=prep_summary["tasks"].get(task),
        )
        task_summaries[task] = tsum
        for cid, sc in case_scores.items():
            per_case[cid][task] = sc
        cov = tsum["coverage"]
        hl = tsum["headline"]
        print(
            f"[track3] {task}: case_mean={hl['case_mean']} 95% CI [{hl['ci95_lo']}, {hl['ci95_hi']}] "
            f"coverage={cov['n_scored']}/{cov['n_targets']}",
            flush=True,
        )

    csv_cols = ["case_id", *[t for t in ("bgr", "sbr") if t in tasks]]
    csv_path = out_dir / "track3_per_case.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=csv_cols)
        wr.writeheader()
        for cid in case_ids:
            wr.writerow(per_case[cid])

    summary = {
        "track": "track3_recall",
        "benchmark": args.benchmark,
        "n_cases": len(case_ids),
        "tasks": task_summaries,
        "prep": prep_summary,
        "media_probe": media_probe_res,
        "per_case_csv": str(csv_path),
    }
    atomic_json(out_dir / "track3_summary.json", summary)
    print(f"[track3] summary written to {out_dir / 'track3_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

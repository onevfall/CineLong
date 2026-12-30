#!/usr/bin/env python3
"""Track 2 CLI — S-MLLM (MLLM-judged Script Semantics) + Seam Audio Continuity & Boundary Metrics.

Use ``--skip-mllm`` to run offline boundary audio metrics (AC, LJ, SG,
Spectral Jump, Transient Ratio, Cut-off Words) with zero external API calls.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..common.io import atomic_json, fnum, write_jsonl
from ..common.stats import bootstrap_ci
from ..common.timeline import ModelTimeline, load_benchmark_cases
from ..common.vlm_client import add_vlm_args, client_from_args
from . import boundary_audio, smllm_judge


def _parse_cases(raw: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw:
        return None
    out = [tok.strip() for item in raw for tok in str(item).split(",") if tok.strip()]
    return out or None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CineLong Track 2 — S-MLLM + Seam Audio Continuity & Boundary Metrics")
    ap.add_argument("--rollout-dir", required=True, help="Directory holding <case_id>/rollout.json + rollout.mp4")
    ap.add_argument("--benchmark", default="bench30", choices=("bench30", "longer15"))
    ap.add_argument("--benchmark-dir", default=None, help="Optional override path to benchmark directory")
    ap.add_argument("--output-dir", required=True, help="Output directory for Track 2 artifacts")
    ap.add_argument("--cases", nargs="*", default=None, help="Optional subset of case IDs")
    ap.add_argument("--device", default="cuda", help="Torch device for CLAP / Whisper (default: cuda)")
    ap.add_argument("--models-dir", default=None, help="Override CINELONG_EVAL_MODELS_DIR")
    ap.add_argument("--verify-frames", action="store_true", help="Verify video frame count against rollout.json")
    ap.add_argument(
        "--skip-mllm", "--skip-vlm", dest="skip_mllm", action="store_true",
        help="Skip S-MLLM and run boundary audio metrics offline with 0 API calls",
    )
    ap.add_argument("--skip-audio", action="store_true", help="Skip boundary audio metrics and run S-MLLM only")
    ap.add_argument("--no-clap", action="store_true", help="Skip CLAP embedding model (CPU-only waveform LJ/SG/Spectral)")
    ap.add_argument("--with-cutoff-words", action="store_true", help="Run word-timestamped Whisper ASR for cut-off word rate")
    ap.add_argument("--whisper-model", default="whisper-large-v3", help="Whisper model for --with-cutoff-words")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent S-MLLM requests (default: 4)")
    ap.add_argument("--parse-retries", type=int, default=2, help="Schema/JSON parse retries per chunk (default: 2)")
    add_vlm_args(ap)
    args = ap.parse_args(argv)

    cases = load_benchmark_cases(args.benchmark, cases=_parse_cases(args.cases), benchmark_root=args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timelines: Dict[str, ModelTimeline] = {}
    for c in cases:
        tl = ModelTimeline.load(args.rollout_dir, c, verify_frames=args.verify_frames)
        if tl is None:
            print(f"[track2] {c.case_id}: no rollout found, skipped", flush=True)
            continue
        timelines[c.case_id] = tl

    if not timelines:
        raise FileNotFoundError(f"No matching rollouts found under {args.rollout_dir}")

    case_ids = sorted(timelines)
    per_case: Dict[str, dict] = {cid: {"case_id": cid} for cid in case_ids}

    # 1. Seam audio continuity + Appendix D.3 boundary metrics
    if not args.skip_audio:
        t0 = time.time()
        clap = None
        if not args.no_clap:
            clap = boundary_audio.ClapContinuityScorer(device=args.device, models_dir=args.models_dir)
        word_asr = None
        if args.with_cutoff_words:
            word_asr = boundary_audio.WordTimestampASR(
                device=args.device, whisper_model=args.whisper_model, models_dir=args.models_dir
            )
        mel = boundary_audio.mel_filterbank()
        seam_rows_all: List[dict] = []
        audio_case_rows: List[dict] = []
        for c in cases:
            if c.case_id not in timelines:
                continue
            s_rows, c_row = boundary_audio.evaluate_boundary_audio_case(
                c, timelines[c.case_id], clap=clap, word_asr=word_asr, mel=mel
            )
            seam_rows_all.extend(s_rows)
            audio_case_rows.append(c_row)
            for k in (
                "clap_ac",
                "loudness_jump_db",
                "gap_sec",
                "spectral_jump_db",
                "transient_ratio_db",
                "cutoff_word_rate",
                "bw_fragment_rate",
                "bw_low_prob_rate",
            ):
                if k in c_row:
                    per_case[c.case_id][k] = c_row[k]
        write_jsonl(out_dir / "boundary_audio.seam.jsonl", seam_rows_all)
        write_jsonl(out_dir / "boundary_audio.case.jsonl", audio_case_rows)
        print(f"[track2] boundary_audio done in {time.time() - t0:.1f}s ({len(seam_rows_all)} seams)", flush=True)

    # 2. S-MLLM Judge
    smllm_coverage: Optional[dict] = None
    media_probe_res: Optional[dict] = None
    if not args.skip_mllm:
        client = client_from_args(args)
        if args.check_media_delivery:
            media_probe_res = client.probe_media_delivery(prefer_video=True)
            print(f"[track2] media delivery probe OK: {media_probe_res}", flush=True)
        t0 = time.time()
        _, smllm_cases, smllm_coverage = smllm_judge.score_smllm_cases(
            cases,
            timelines,
            client,
            out_dir,
            workers=args.workers,
            parse_retries=args.parse_retries,
        )
        for row in smllm_cases:
            per_case[row["case_id"]]["smllm"] = row["smllm"]
            per_case[row["case_id"]]["smllm_n_scored"] = row["n_scored"]
            per_case[row["case_id"]]["smllm_n_expected"] = row["n_expected"]
        print(
            f"[track2] smllm done in {time.time() - t0:.1f}s "
            f"({smllm_coverage['n_scored_chunks']}/{smllm_coverage['n_expected_chunks']} chunks scored)",
            flush=True,
        )

    all_cols = ["case_id"]
    for cid in case_ids:
        for k in per_case[cid]:
            if k not in all_cols:
                all_cols.append(k)

    csv_path = out_dir / "track2_per_case.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=all_cols)
        wr.writeheader()
        for cid in case_ids:
            wr.writerow(per_case[cid])

    metric_cols = [
        c
        for c in all_cols
        if c not in {"case_id", "smllm_n_scored", "smllm_n_expected"}
    ]
    metrics_summary: dict = {}
    for col in metric_cols:
        vals = [per_case[cid][col] for cid in case_ids if isinstance(per_case[cid].get(col), (int, float))]
        mean_v, lo, hi = bootstrap_ci(vals, metric=col, pair_id=f"track2:{args.benchmark}")
        metrics_summary[col] = {
            "mean": fnum(mean_v),
            "ci95_lo": fnum(lo),
            "ci95_hi": fnum(hi),
            "n_cases": len(vals),
            "n_total": len(case_ids),
        }

    summary = {
        "track": "track2_smllm_audio",
        "benchmark": args.benchmark,
        "n_cases": len(case_ids),
        "metrics": metrics_summary,
        "smllm_coverage": smllm_coverage,
        "media_probe": media_probe_res,
        "per_case_csv": str(csv_path),
    }
    atomic_json(out_dir / "track2_summary.json", summary)
    print(f"[track2] summary written to {out_dir / 'track2_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Merge Track 1-4 evaluation outputs into unified summary CSV/JSON + optional paired CIs.

Example:
  python scripts/aggregate_report.py --eval-dir ./eval_out/bench30
  python scripts/aggregate_report.py --eval-dir ./eval_out/bench30 --reference-csv ./ref/per_case_all.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.common.io import atomic_json, fnum  # noqa: E402
from eval.common.stats import apply_holm_inplace, bootstrap_ci, paired_comparison  # noqa: E402

# (column_name, display_label, direction, holm_family)
METRIC_SPECS: Sequence[Tuple[str, str, str, str]] = (
    ("cut_f1", "Cut F1 (@0.5s)", "up", "track1_deterministic"),
    ("spr", "Speech Recall (SPR)", "up", "track1_deterministic"),
    ("clip_score", "CLIP Score", "up", "track1_deterministic"),
    ("lse_c", "SyncNet LSE-C", "up", "track1_deterministic"),
    ("lse_d", "SyncNet LSE-D", "down", "track1_deterministic"),
    ("vc", "Voice Consistency (VC)", "up", "track1_deterministic"),
    ("smllm", "MLLM-judged Script Semantics (S-MLLM)", "up", "track2_smllm"),
    ("clap_ac", "Audio Continuity (AC)", "up", "track2_audio"),
    ("loudness_jump_db", "Loudness Jump (LJ, dB)", "down", "track2_audio"),
    ("gap_sec", "Silence Gap (SG, s)", "down", "track2_audio"),
    ("spectral_jump_db", "Spectral Jump (dB)", "down", "track2_audio"),
    ("transient_ratio_db", "Transient Ratio (dB)", "down", "track2_audio"),
    ("cutoff_word_rate", "Cut-off Word Rate", "down", "track2_audio"),
    ("bgr", "Background Recall (BGR)", "up", "track3_recall"),
    ("sbr", "Subject Recall (SBR)", "up", "track3_recall"),
    ("iq", "VBench Imaging Quality (IQ)", "up", "track4_vbench"),
    ("sbc", "VBench Subject Consistency (SBC)", "up", "track4_vbench"),
    ("bgc", "VBench Background Consistency (BGC)", "up", "track4_vbench"),
    # Declared secondary diagnostic score columns (separate Holm families)
    ("cut_f1@1.0", "Cut F1 (@1.0s)", "up", "track1_diagnostics"),
    ("spr_chunk_mean", "Speech Recall (Chunk Mean)", "up", "track1_diagnostics"),
    ("lse_c_best", "SyncNet LSE-C (Best Track)", "up", "track1_diagnostics"),
    ("bw_fragment_rate", "Boundary Word Fragment Rate", "down", "track2_audio_diagnostics"),
    ("bw_low_prob_rate", "Boundary Low-Prob Word Rate", "down", "track2_audio_diagnostics"),
)

# Metadata / coverage count columns preserved in per_case_all.csv but excluded from metric significance tests.
NON_SCORE_COLUMNS = frozenset({"n_shots", "smllm_n_scored", "smllm_n_expected"})


def read_per_case_csv(path: Path) -> Dict[str, Dict[str, float]]:
    """Read a per-case CSV into ``{case_id: {col: float}}``."""
    out: Dict[str, Dict[str, float]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = str(row.get("case_id") or "").strip()
            if not cid:
                continue
            vals = out.setdefault(cid, {})
            for k, v in row.items():
                if k == "case_id" or v is None or str(v).strip() == "":
                    continue
                try:
                    fv = float(v)
                    if not math.isnan(fv) and not math.isinf(fv):
                        vals[k] = fv
                except ValueError:
                    continue
    return out


def merge_track_tables(eval_dir: Path, track_csvs: Optional[Dict[str, Path]] = None) -> Dict[str, Dict[str, float]]:
    """Merge per-case CSVs across Tracks 1-4 into one table keyed by ``case_id``."""
    defaults = {
        "track1": eval_dir / "track1" / "track1_per_case.csv",
        "track2": eval_dir / "track2" / "track2_per_case.csv",
        "track3": eval_dir / "track3" / "track3_per_case.csv",
        "track4": eval_dir / "track4" / "track4_per_case.csv",
    }
    paths = {**defaults, **(track_csvs or {})}
    merged: Dict[str, Dict[str, float]] = {}
    for path in paths.values():
        table = read_per_case_csv(path)
        for cid, cols in table.items():
            merged.setdefault(cid, {}).update(cols)
    return merged


def build_report(
    eval_dir: Path,
    *,
    output_dir: Optional[Path] = None,
    reference_csv: Optional[Path] = None,
    track_csvs: Optional[Dict[str, Path]] = None,
    seed: int = 20260922,
    n_resamples: int = 10_000,
) -> dict:
    """Aggregate Tracks 1-4 into ``per_case_all.csv``, ``summary.csv``, ``summary.json``, and optional paired tests."""
    out_dir = Path(output_dir or eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = merge_track_tables(eval_dir, track_csvs=track_csvs)
    case_ids = sorted(merged)

    spec_by_col = {col: (label, direction, family) for col, label, direction, family in METRIC_SPECS}
    present_cols: List[str] = [col for col, _, _, _ in METRIC_SPECS if any(col in merged[c] for c in case_ids)]
    extra_cols = sorted(
        {k for c in case_ids for k in merged[c]} - set(present_cols)
    )
    all_cols = present_cols + extra_cols

    # 1. Unified per-case CSV
    per_case_path = out_dir / "per_case_all.csv"
    with per_case_path.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["case_id", *all_cols])
        wr.writeheader()
        for cid in case_ids:
            wr.writerow({"case_id": cid, **{k: merged[cid].get(k) for k in all_cols}})

    # 2. Summary table with deterministic bootstrap 95% CIs (score columns only)
    summary_rows: List[dict] = []
    for col in present_cols:
        label, direction, family = spec_by_col[col]
        vals = [merged[c][col] for c in case_ids if col in merged[c]]
        mean_v, lo, hi = bootstrap_ci(
            vals,
            n_resamples=n_resamples,
            seed=seed,
            metric=col,
            pair_id="summary",
        )
        summary_rows.append(
            {
                "metric": col,
                "label": label,
                "direction": direction,
                "family": family,
                "n_cases": len(vals),
                "n_total": len(case_ids),
                "mean": fnum(mean_v),
                "ci95_lo": fnum(lo),
                "ci95_hi": fnum(hi),
            }
        )

    summary_csv_path = out_dir / "summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        fields = ["metric", "label", "direction", "family", "n_cases", "n_total", "mean", "ci95_lo", "ci95_hi"]
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(summary_rows)

    # 3. Optional paired comparison against reference CSV with Holm-Bonferroni correction
    # Restricted strictly to declared score columns in METRIC_SPECS (never coverage/count columns).
    paired_rows: List[dict] = []
    if reference_csv is not None:
        ref_table = read_per_case_csv(Path(reference_csv))
        for col in present_cols:
            if col in NON_SCORE_COLUMNS or col not in spec_by_col:
                continue
            label, direction, family = spec_by_col[col]
            arm_scores = {c: merged[c][col] for c in case_ids if col in merged[c]}
            ref_scores = {c: ref_table[c][col] for c in ref_table if col in ref_table[c]}
            comp = paired_comparison(
                arm_scores,
                ref_scores,
                metric=col,
                direction=direction,
                pair_id=f"vs:{Path(reference_csv).stem}",
                seed=seed,
                n_resamples=n_resamples,
            )
            if comp is not None:
                comp["label"] = label
                comp["family"] = family
                paired_rows.append(comp)

        for family in sorted({r["family"] for r in paired_rows}):
            apply_holm_inplace([r for r in paired_rows if r["family"] == family])

        paired_csv_path = out_dir / "paired_vs_reference.csv"
        with paired_csv_path.open("w", encoding="utf-8", newline="") as fh:
            pfields = [
                "metric",
                "label",
                "direction",
                "family",
                "n_pairs",
                "arm_mean",
                "ref_mean",
                "delta",
                "ci_lo",
                "ci_hi",
                "p_perm",
                "p_holm",
                "p_method",
                "wins",
                "ties",
                "win_rate",
            ]
            wr = csv.DictWriter(fh, fieldnames=pfields, extrasaction="ignore")
            wr.writeheader()
            for r in paired_rows:
                wr.writerow(
                    {
                        **r,
                        "arm_mean": fnum(r["arm_mean"]),
                        "ref_mean": fnum(r["ref_mean"]),
                        "delta": fnum(r["delta"]),
                        "ci_lo": fnum(r["ci_lo"]),
                        "ci_hi": fnum(r["ci_hi"]),
                        "p_perm": fnum(r["p_perm"], 6),
                        "p_holm": fnum(r["p_holm"], 6),
                        "win_rate": fnum(r["win_rate"]),
                    }
                )

    report = {
        "eval_dir": str(eval_dir),
        "n_cases": len(case_ids),
        "summary": summary_rows,
        "paired_vs_reference": paired_rows,
        "artifacts": {
            "per_case_csv": str(per_case_path),
            "summary_csv": str(summary_csv_path),
            "paired_csv": str(out_dir / "paired_vs_reference.csv") if reference_csv is not None else None,
        },
    }
    atomic_json(out_dir / "summary.json", report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate CineLong Track 1-4 evaluation results")
    ap.add_argument("--eval-dir", required=True, help="Root directory containing track1/, track2/, track3/, track4/")
    ap.add_argument("--output-dir", default=None, help="Output directory for merged CSV/JSON (default: --eval-dir)")
    ap.add_argument("--reference-csv", default=None, help="Optional reference per_case_all.csv for paired CIs + Holm tests")
    ap.add_argument("--seed", type=int, default=20260922, help="Bootstrap / permutation RNG seed")
    ap.add_argument("--n-resamples", type=int, default=10_000, help="Bootstrap resamples (default: 10000)")
    args = ap.parse_args(argv)

    report = build_report(
        Path(args.eval_dir),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        reference_csv=Path(args.reference_csv) if args.reference_csv else None,
        seed=args.seed,
        n_resamples=args.n_resamples,
    )
    print(f"[aggregate_report] merged {report['n_cases']} cases -> {report['artifacts']['summary_csv']}")
    for row in report["summary"]:
        print(
            f"  {row['metric']:20s} ({row['direction']:4s}): {row['mean']}  "
            f"95% CI [{row['ci95_lo']}, {row['ci95_hi']}]  (n={row['n_cases']}/{row['n_total']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

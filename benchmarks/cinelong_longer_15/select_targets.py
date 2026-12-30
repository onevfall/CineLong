#!/usr/bin/env python3
"""Deterministic SBR and BGR target derivation for ``cinelong_longer_15``.

Derives the exact fixed Background Recall (BGR, ``scene_return_targets.jsonl``)
and Subject Recall (SBR, ``subject_mem_pairs.jsonl``) target sets purely from
the frozen per-case registries (``cases/<case_id>/registry.json``,
``cases/<case_id>/script_meta.json``) and ``eval_manifest.json``.

Scoring rules (strictly enforced):
  1. Primary SBR and BGR metrics use ONLY registry returns marked
     ``designed=true`` (plus ``control=true`` short-gap control returns for
     SBR). Undesigned returns are excluded.
  2. Animals and fantasy creatures are never memory targets (SBR requires
     ``kind == "human"`` and ``sbr_registered == true``).
  3. Every designed/control return is retained (no per-case cap).
  4. SBR shot-pair ranking is script-only and deterministic:
       ``(tier, -min(duration_a, duration_b), shot_idx_a, shot_idx_b)``
     where ``tier = 2 - ((len(subjects_a) == 1) + (len(subjects_b) == 1))``
     prefers single-subject shots (tier 0 > tier 1 > tier 2) and longer
     scripted durations.
  5. Offset buckets (chunk duration = 345 / 24 = 14.375 s; gap = b - a - 1;
     keyframe offset interval = ``[gap, gap + 1] * 14.375`` s):
       - ``control``: control returns (gap 1, 14.375--28.75 s)
       - ``within_horizon``: ``offset_hi <= horizon_sec`` (gaps 5, 8; <= 129.375 s)
       - ``beyond_horizon``: ``offset_lo >= 158.125`` (gaps >= 11; 158.125--359.375 s)
       - ``boundary``: anything strictly in between (none in this benchmark)

Usage:
    python3 -B select_targets.py [--cases-dir cases] [--manifest eval_manifest.json]
                                 [--out targets] [--horizon-sec 148.0]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.dont_write_bytecode = True

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_DIR = BENCH_DIR / "cases"
DEFAULT_MANIFEST = BENCH_DIR / "eval_manifest.json"
DEFAULT_OUT_DIR = BENCH_DIR / "targets"

DEFAULT_HORIZON_SEC = 148.0  # Longest training video in CineLong-709K (148 s)
BEYOND_LO_SEC = 158.125      # Lower edge of gap-11 offset interval (11 * 14.375 s)
DEFAULT_MAX_SUBJECTS = 3

_SUBJ_RE = re.compile(r"<Subject\s+(\d+)>")


def subject_tags(text: str) -> List[int]:
    """Return sorted unique integer subject IDs referenced in ``text``."""
    return sorted({int(m) for m in _SUBJ_RE.findall(text)})


def assign_bucket(control: bool, lo: float, hi: float, horizon_sec: float = DEFAULT_HORIZON_SEC) -> str:
    """Assign an offset bucket (``control``, ``within_horizon``, ``beyond_horizon``, or ``boundary``)."""
    if control:
        return "control"
    if hi <= horizon_sec:
        return "within_horizon"
    if lo >= BEYOND_LO_SEC:
        return "beyond_horizon"
    return "boundary"


def _count(rows: List[dict], key_fn) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for row in rows:
        k = str(key_fn(row))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def derive_targets(
    cases_dir: Path = DEFAULT_CASES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    horizon_sec: float = DEFAULT_HORIZON_SEC,
    max_subjects: int = DEFAULT_MAX_SUBJECTS,
) -> Tuple[List[dict], List[dict], dict]:
    """Derive deterministic BGR and SBR targets from frozen case registries and manifest.

    Returns ``(bgr_targets, sbr_targets, stats)``.
    """
    cases_dir = Path(cases_dir)
    manifest_path = Path(manifest_path)

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_cases = {c["case_id"]: c for c in manifest_data["cases"]}
    ordered_case_ids = [c["case_id"] for c in manifest_data["cases"]]

    bgr_targets: List[dict] = []
    sbr_targets: List[dict] = []

    for cid in ordered_case_ids:
        cdir = cases_dir / cid
        meta_path = cdir / "script_meta.json"
        reg_path = cdir / "registry.json"
        if not meta_path.is_file() or not reg_path.is_file():
            raise FileNotFoundError(f"Missing script_meta.json or registry.json for case {cid} in {cdir}")

        script_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        mc = manifest_cases[cid]
        chunks = {int(ch["chunk_index"]): ch for ch in mc["chunks"]}
        n_chunks = int(mc["n_chunks"])

        if n_chunks != int(registry["n_chunks"]) or n_chunks != int(script_meta["n_chunks"]):
            raise ValueError(
                f"{cid}: n_chunks mismatch (manifest={n_chunks}, "
                f"registry={registry['n_chunks']}, script_meta={script_meta['n_chunks']})"
            )

        present = {
            k: {s for sh in ch["shots"] for s in subject_tags(sh["text"])}
            for k, ch in chunks.items()
        }
        common = {"n_chunks": n_chunks, "domain": str(script_meta["domain"])}

        # ------------------------------------------------------------------ SBR (subject_mem)
        for rr in registry["subject_returns"]:
            if not (rr["designed"] or rr["control"]):
                continue
            if rr["kind"] != "human" or not rr["sbr_registered"]:
                raise ValueError(f"{cid}: designed/control return of a non-registered subject: {rr}")

            k, ia, ib = int(rr["subject"]), int(rr["a"]), int(rr["b"])
            shots_a = [
                sh for sh in chunks[ia]["shots"]
                if k in subject_tags(sh["text"]) and 1 <= len(subject_tags(sh["text"])) <= max_subjects
            ]
            shots_b = [chunks[ib]["shots"][int(lab) - 1] for lab in rr["return_shots"]]
            shots_b = [
                sh for sh in shots_b
                if k in subject_tags(sh["text"]) and 1 <= len(subject_tags(sh["text"])) <= max_subjects
            ]
            if not shots_a or not shots_b:
                raise ValueError(f"{cid} s{k} c{ia}->c{ib}: no eligible candidate shot pair")

            pairs = []
            for sa, sb in itertools.product(shots_a, shots_b):
                na, nb = len(subject_tags(sa["text"])), len(subject_tags(sb["text"]))
                tier = 2 - ((na == 1) + (nb == 1))
                dmin = min(float(sa["duration_sec"]), float(sb["duration_sec"]))
                pairs.append({"tier": tier, "dmin": dmin, "sa": sa, "sb": sb})
            pairs.sort(key=lambda p: (p["tier"], -p["dmin"], int(p["sa"]["index"]), int(p["sb"]["index"])))

            chosen = pairs[0]
            sa, sb = chosen["sa"], chosen["sb"]
            lo, hi = float(rr["keyframe_offset_sec"][0]), float(rr["keyframe_offset_sec"][1])
            absent = [x for x in range(ia + 1, ib) if k not in present[x]]
            ret_id = f"sret_{cid}_s{k}_a{ia:02d}_b{ib:02d}"

            if absent != list(range(ia + 1, ib)) and not rr["control"]:
                raise ValueError(f"{ret_id}: subject unexpectedly present between chunks {ia} and {ib}: absent={absent}")

            sbr_targets.append({
                "target_id": f"mem_{cid}_s{k}_c{ia:02d}s{int(sa['index'])}_c{ib:02d}s{int(sb['index'])}",
                "case_id": cid,
                "subject": k,
                "tier": int(chosen["tier"]),
                "a": {"chunk_index": ia, "shot": int(sa["index"]), "subjects": subject_tags(sa["text"])},
                "b": {"chunk_index": ib, "shot": int(sb["index"]), "subjects": subject_tags(sb["text"])},
                "absent": absent,
                "meta": {
                    "return_id": ret_id,
                    "task": "sbr",
                    "designed": bool(rr["designed"]),
                    "control": bool(rr["control"]),
                    "gap": int(rr["gap"]),
                    "offset_sec": [lo, hi],
                    "offset_mid_sec": (lo + hi) / 2.0,
                    "bucket": assign_bucket(bool(rr["control"]), lo, hi, horizon_sec),
                    "source_mid_chain": ia >= 1,
                    "speaks_in_a": bool(rr["speaks_in_a"]),
                    "speaks_in_b": bool(rr["speaks_in_b"]),
                    "return_shots": [int(x) for x in rr["return_shots"]],
                    "shot_labels": [int(sa["label"]), int(sb["label"])],
                    "n_candidate_pairs": len(pairs),
                    "pair_rank": 0,
                    **common,
                },
            })

        # ------------------------------------------------------------------ BGR (scene_return)
        for lr in registry["location_returns"]:
            if not lr["designed"]:
                continue
            ia, ib = int(lr["a"]), int(lr["b"])
            phrase = str(lr["phrase"])
            if (
                phrase.lower() not in chunks[ia]["scene_setting"].lower()
                or phrase.lower() not in chunks[ib]["scene_setting"].lower()
            ):
                raise ValueError(
                    f"return_{cid}_c{ia:02d}_c{ib:02d}: location phrase {phrase!r} "
                    f"not found in both scene_settings"
                )
            lo, hi = float(lr["keyframe_offset_sec"][0]), float(lr["keyframe_offset_sec"][1])
            bgr_targets.append({
                "target_id": f"return_{cid}_c{ia:02d}_c{ib:02d}",
                "case_id": cid,
                "a": ia,
                "b": ib,
                "location": phrase,
                "meta": {
                    "return_id": f"lret_{cid}_{lr['scene']}_a{ia:02d}_b{ib:02d}",
                    "task": "bgr",
                    "designed": True,
                    "control": False,
                    "scene": str(lr["scene"]),
                    "gap": int(lr["gap"]),
                    "offset_sec": [lo, hi],
                    "offset_mid_sec": (lo + hi) / 2.0,
                    "bucket": assign_bucket(False, lo, hi, horizon_sec),
                    "source_mid_chain": ia >= 1,
                    "shot1_wide": bool(lr["shot1_wide"]),
                    **common,
                },
            })

    stats = _summarize(bgr_targets, sbr_targets, horizon_sec=horizon_sec, n_cases=len(ordered_case_ids))
    return bgr_targets, sbr_targets, stats


def _summarize(bgr: List[dict], sbr: List[dict], horizon_sec: float, n_cases: int) -> dict:
    payload = json.dumps([bgr, sbr], sort_keys=True, ensure_ascii=False).encode("utf-8")
    summary = {
        "n_cases": n_cases,
        "horizon_sec": horizon_sec,
        "targets_sig": hashlib.sha256(payload).hexdigest()[:16],
    }
    for name, rows in (("bgr", bgr), ("sbr", sbr)):
        entry = {
            "total": len(rows),
            "designed": sum(1 for r in rows if r["meta"]["designed"] and not r["meta"]["control"]),
            "control": sum(1 for r in rows if r["meta"]["control"]),
            "by_bucket": _count(rows, lambda r: r["meta"]["bucket"]),
            "by_gap": _count(rows, lambda r: r["meta"]["gap"]),
            "by_n_chunks": _count(rows, lambda r: r["meta"]["n_chunks"]),
            "by_domain": _count(rows, lambda r: r["meta"]["domain"]),
        }
        if name == "sbr":
            entry["by_tier"] = _count(rows, lambda r: r["tier"])
        summary[name] = entry
    return summary


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Derive deterministic BGR and SBR target sets for cinelong_longer_15.",
    )
    ap.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES_DIR, help="Directory of per-case metadata/registry folders")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to eval_manifest.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for target JSONL files")
    ap.add_argument("--horizon-sec", type=float, default=DEFAULT_HORIZON_SEC, help="Training horizon threshold in seconds (default: 148.0)")
    ap.add_argument("--max-subjects", type=int, default=DEFAULT_MAX_SUBJECTS, help="Max subjects per candidate SBR shot (default: 3)")
    ap.add_argument("--stats-out", type=Path, default=None, help="Optional path to write summary stats JSON")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout summary")
    args = ap.parse_args(argv)

    bgr, sbr, stats = derive_targets(
        cases_dir=args.cases_dir,
        manifest_path=args.manifest,
        horizon_sec=args.horizon_sec,
        max_subjects=args.max_subjects,
    )
    write_jsonl(args.out / "scene_return_targets.jsonl", bgr)
    write_jsonl(args.out / "subject_mem_pairs.jsonl", sbr)

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

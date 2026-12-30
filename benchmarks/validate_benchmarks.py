#!/usr/bin/env python3
"""Standalone validator for CineLong benchmark suites.

Checks both ``cinelong_bench_30`` and ``cinelong_longer_15`` for:
  1. Required file presence and SHA-256 / byte-size parity with ``MANIFEST.json``.
  2. CSV schema, exact row/case counts, contiguous chunk indexing, 345-frame spans,
     and empty ``local_path``.
  3. ``eval_manifest.json`` schema, exact CSV prompt parity, non-empty ``locations``,
     empty ``gt_video``, and shot/dialogue integrity.
  4. Per-case registry / validation parity for ``cinelong_longer_15`` (0 errors,
     0 warnings across all 15 cases and 5 domains).
  5. BGR and SBR target schemas, exact counts/buckets, and strict referential
     integrity against ``eval_manifest.json``.
  6. Release hygiene: zero absolute/internal filesystem paths, zero private
     usernames/company/run identifiers, zero actor IP tags, and zero forbidden
     directories.

Usage:
    python3 -B benchmarks/validate_benchmarks.py [--benchmarks-root benchmarks]
                                                 [--benchmark all|cinelong_bench_30|cinelong_longer_15]
                                                 [--json]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
csv.field_size_limit(sys.maxsize)

DEFAULT_BENCHMARKS_ROOT = Path(__file__).resolve().parent

CSV_COLUMNS = [
    "eval_case_id",
    "quota_lang",
    "video_id",
    "local_path",
    "chunk_index",
    "n_chunks",
    "source_start_frame",
    "source_end_frame",
    "n_shots",
    "prompt",
]

EXPECTED_BENCH30_CASES = [f"classic_v2_{i:03d}" for i in range(1, 31)]
EXPECTED_LONGER15_CASES = [
    "original_v1_001", "original_v1_002", "original_v1_003", "original_v1_005", "original_v1_006",
    "original_v1_008", "original_v1_009", "original_v1_010", "original_v1_011", "original_v1_012",
    "original_v1_013", "original_v1_016", "original_v1_017", "original_v1_018", "original_v1_019",
]
EXPECTED_LONGER15_30CHUNK = {
    "original_v1_001", "original_v1_002", "original_v1_003", "original_v1_005", "original_v1_006",
}
EXPECTED_LONGER15_DOMAINS = {
    "drama", "interview_podcast", "nature_doc", "sports_fitness", "travel_vlog",
}

CHUNK_FRAMES = 345
CHUNK_SEC = 14.375

_SUBJ_RE = re.compile(r"<Subject\s+(\d+)>")
_TOKEN_UNDERSCORE_RE = re.compile(r"[a-z0-9_]+")
_TOKEN_ALNUM_RE = re.compile(r"[a-z0-9]+")

# Generic path and IP-tag hygiene patterns (avoids embedding private literals).
_HYGIENE_REGEXES: List[Tuple[str, re.Pattern]] = [
    ("absolute_unix_path", re.compile(
        r"(?:^|[\s\"'`(\[{=,:])/(?:root|home|Users|lustre|mnt|data|scratch|gpfs)/"
    )),
    ("internal_mount_path", re.compile(
        r"(?:^|[\s\"'`(\[{=,:])/(?:[a-z0-9]+_[a-z0-9_]+)(?:/|[\s\"'`)\]},;]|$)"
    )),
    ("s3_uri", re.compile(r"\bs3://", re.IGNORECASE)),
    ("windows_abs_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\")),
    ("identified_ip_tag", re.compile(r"\[Identified\s+IP\b", re.IGNORECASE)),
]

# 16-hex SHA-256 digests of forbidden private tokens (usernames, company names,
# internal mount prefixes, internal directory/arm names). Stored hashed so no
# private identifier appears in plaintext in the public repository.
_FORBIDDEN_TOKEN_HASHES = frozenset({
    "01861515c2250ab0",
    "0201650a81d9b752",
    "06ebc79fc068d474",
    "18b70ec750094b2a",
    "2b9763673ea6eb3e",
    "2f458154f28d2c32",
    "4d971f04ef1a58b6",
    "651a5ad0cc767fd7",
    "7695ab0b346f6d2c",
    "8a105898989c6e17",
    "8abe43a7f9a7bd94",
    "8eef050cc58e9a9a",
    "8fcc201281220e15",
    "9ee4e4333c56f7cc",
    "bab074b691ae996e",
    "cc5ad8303e5e3a0f",
    "e312094d7b5795ad",
})

_FORBIDDEN_DIR_NAMES = frozenset({"ip"})
_HYGIENE_TEXT_EXTS = frozenset({".csv", ".json", ".jsonl", ".md", ".py", ".txt", ".tsv", ".yaml", ".yml", ""})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _subject_tags(text: str) -> List[int]:
    return sorted({int(x) for x in _SUBJ_RE.findall(text)})


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def scan_text_hygiene(text: str, rel_label: str) -> List[str]:
    """Scan a single text payload for path leaks, IP tags, or forbidden tokens."""
    errors: List[str] = []
    for name, pat in _HYGIENE_REGEXES:
        m = pat.search(text)
        if m:
            snippet = text[max(0, m.start() - 25):min(len(text), m.end() + 25)].replace("\n", " ")
            errors.append(f"[hygiene:{name}] {rel_label}: matched {snippet!r}")
    lower = text.lower()
    seen_hashes = set()
    for regex in (_TOKEN_UNDERSCORE_RE, _TOKEN_ALNUM_RE):
        for tok in regex.findall(lower):
            if len(tok) < 3:
                continue
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16]
            if digest in _FORBIDDEN_TOKEN_HASHES and digest not in seen_hashes:
                seen_hashes.add(digest)
                errors.append(f"[hygiene:forbidden_token] {rel_label}: matched denylisted token digest {digest}")
    return errors


def check_tree_hygiene(root: Path) -> Tuple[int, List[str]]:
    """Scan all text files and directory names under ``root`` for hygiene violations."""
    errors: List[str] = []
    scanned = 0
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts or p.name.startswith("."):
            continue
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            name_l = p.name.lower()
            digest = hashlib.sha256(name_l.encode("utf-8")).hexdigest()[:16]
            if name_l in _FORBIDDEN_DIR_NAMES or digest in _FORBIDDEN_TOKEN_HASHES:
                errors.append(f"[hygiene:forbidden_dir] {rel}")
            continue
        if p.suffix.lower() not in _HYGIENE_TEXT_EXTS:
            continue
        scanned += 1
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"[hygiene:non_utf8] {rel}")
            continue
        errors.extend(scan_text_hygiene(content, rel))
    return scanned, errors


def _validate_manifest_checksums(bdir: Path, errors: List[str]) -> Optional[dict]:
    mpath = bdir / "MANIFEST.json"
    if not mpath.is_file():
        errors.append(f"{bdir.name}: missing MANIFEST.json")
        return None
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        errors.append(f"{bdir.name}: MANIFEST.json missing non-empty 'files' map")
        return manifest

    actual_files = set()
    for p in sorted(bdir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "MANIFEST.json" or p.name.startswith(".") or "__pycache__" in p.parts:
            continue
        actual_files.add(p.relative_to(bdir).as_posix())

    listed_files = set(files.keys())
    for extra in sorted(actual_files - listed_files):
        errors.append(f"{bdir.name}: file not listed in MANIFEST.json: {extra}")
    for missing in sorted(listed_files - actual_files):
        errors.append(f"{bdir.name}: file listed in MANIFEST.json is missing on disk: {missing}")

    for rel, meta in sorted(files.items()):
        p = bdir / rel
        if not p.is_file():
            continue
        actual_size = p.stat().st_size
        if actual_size != meta.get("bytes"):
            errors.append(f"{bdir.name}: size mismatch for {rel} (expected {meta.get('bytes')}, got {actual_size})")
        actual_sha = sha256_file(p)
        if actual_sha != meta.get("sha256"):
            errors.append(f"{bdir.name}: SHA-256 mismatch for {rel}")
    return manifest


def _validate_csv_and_manifest(
    bdir: Path,
    expected_cases: Sequence[str],
    expected_rows: int,
    errors: List[str],
) -> Tuple[Dict[str, dict], dict]:
    csv_path = bdir / "rollout_chunk_level.csv"
    man_path = bdir / "eval_manifest.json"
    summary: dict = {}

    if not csv_path.is_file():
        errors.append(f"{bdir.name}: missing rollout_chunk_level.csv")
        return {}, summary
    if not man_path.is_file():
        errors.append(f"{bdir.name}: missing eval_manifest.json")
        return {}, summary

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        rows = list(reader)

    if cols != CSV_COLUMNS:
        errors.append(f"{bdir.name}: CSV columns mismatch: got {cols}, expected {CSV_COLUMNS}")
    if len(rows) != expected_rows:
        errors.append(f"{bdir.name}: CSV row count {len(rows)} != expected {expected_rows}")

    csv_by_case: Dict[str, List[dict]] = {}
    for idx, row in enumerate(rows):
        cid = row["eval_case_id"]
        csv_by_case.setdefault(cid, []).append(row)
        if row["local_path"].strip():
            errors.append(f"{bdir.name}: CSV row {idx} has non-empty local_path: {row['local_path']!r}")
        if not row["prompt"].strip():
            errors.append(f"{bdir.name}: CSV row {idx} has empty prompt")
        sf, ef = int(row["source_start_frame"]), int(row["source_end_frame"])
        if ef - sf != CHUNK_FRAMES:
            errors.append(f"{bdir.name}: CSV row {idx} ({cid}) frame span {ef - sf} != {CHUNK_FRAMES}")

    if list(csv_by_case.keys()) != list(expected_cases):
        errors.append(f"{bdir.name}: CSV case IDs do not match expected list/order")

    for cid, crows in csv_by_case.items():
        n = len(crows)
        idxs = [int(r["chunk_index"]) for r in crows]
        if idxs != list(range(n)):
            errors.append(f"{bdir.name}: {cid} non-contiguous chunk_index: {idxs[:5]}...")
        if any(int(r["n_chunks"]) != n for r in crows):
            errors.append(f"{bdir.name}: {cid} n_chunks column inconsistent with row count {n}")

    # Validate eval_manifest.json
    man = json.loads(man_path.read_text(encoding="utf-8"))
    bench_dir_val = str(man.get("bench_dir", ""))
    if bench_dir_val.startswith("/") or "\\" in bench_dir_val:
        errors.append(f"{bdir.name}: eval_manifest.json bench_dir must be portable, got {bench_dir_val!r}")
    if man.get("n_cases") != len(expected_cases) or len(man.get("cases", [])) != len(expected_cases):
        errors.append(
            f"{bdir.name}: eval_manifest.json case count mismatch "
            f"(n_cases={man.get('n_cases')}, len={len(man.get('cases', []))}, expected={len(expected_cases)})"
        )

    man_by_case: Dict[str, dict] = {}
    total_shots = 0
    total_dlg = 0
    for c in man.get("cases", []):
        cid = c["case_id"]
        man_by_case[cid] = c
        if str(c.get("gt_video", "")).strip():
            errors.append(f"{bdir.name}: {cid} has non-empty gt_video: {c.get('gt_video')!r}")
        if not str(c.get("locations", "")).strip():
            errors.append(f"{bdir.name}: {cid} has empty locations in eval_manifest.json")
        crows = csv_by_case.get(cid, [])
        if int(c["n_chunks"]) != len(crows) or len(c["chunks"]) != len(crows):
            errors.append(f"{bdir.name}: {cid} manifest chunk count mismatch vs CSV")
            continue
        for ch, row in zip(c["chunks"], crows):
            if int(ch["chunk_index"]) != int(row["chunk_index"]):
                errors.append(f"{bdir.name}: {cid} chunk_index mismatch between manifest and CSV")
            if ch.get("h3_prompt") != row["prompt"]:
                errors.append(f"{bdir.name}: {cid} c{ch['chunk_index']:02d} h3_prompt != CSV prompt")
            if abs(float(ch.get("duration_sec", 0.0)) - CHUNK_SEC) > 1e-6:
                errors.append(f"{bdir.name}: {cid} c{ch['chunk_index']:02d} duration_sec != {CHUNK_SEC}")
            shots = ch.get("shots") or []
            if not shots:
                errors.append(f"{bdir.name}: {cid} c{ch['chunk_index']:02d} has no shots")
            if [int(s["index"]) for s in shots] != list(range(len(shots))):
                errors.append(f"{bdir.name}: {cid} c{ch['chunk_index']:02d} non-contiguous shot indices")
            total_shots += len(shots)
            total_dlg += len(ch.get("dialogue_lines") or [])

    if list(man_by_case.keys()) != list(expected_cases):
        errors.append(f"{bdir.name}: eval_manifest.json case order does not match expected case IDs")

    summary.update({
        "cases": len(man_by_case),
        "chunks": len(rows),
        "shots": total_shots,
        "dialogue_lines": total_dlg,
    })
    return man_by_case, summary


def _validate_targets(
    bdir: Path,
    man_by_case: Dict[str, dict],
    expected_bgr: int,
    expected_sbr: int,
    errors: List[str],
    expected_bgr_cases: Optional[int] = None,
    expected_sbr_cases: Optional[int] = None,
) -> dict:
    bgr_path = bdir / "targets" / "scene_return_targets.jsonl"
    sbr_path = bdir / "targets" / "subject_mem_pairs.jsonl"
    stats: dict = {}

    if not bgr_path.is_file():
        errors.append(f"{bdir.name}: missing targets/scene_return_targets.jsonl")
        return stats
    if not sbr_path.is_file():
        errors.append(f"{bdir.name}: missing targets/subject_mem_pairs.jsonl")
        return stats

    bgr_rows = _read_jsonl(bgr_path)
    sbr_rows = _read_jsonl(sbr_path)

    if len(bgr_rows) != expected_bgr:
        errors.append(f"{bdir.name}: BGR target count {len(bgr_rows)} != expected {expected_bgr}")
    if len(sbr_rows) != expected_sbr:
        errors.append(f"{bdir.name}: SBR target count {len(sbr_rows)} != expected {expected_sbr}")

    bgr_ids = set()
    bgr_cases = set()
    for i, t in enumerate(bgr_rows):
        for req in ("target_id", "case_id", "a", "b", "location"):
            if req not in t:
                errors.append(f"{bdir.name}: BGR row {i} missing key {req!r}")
        tid, cid = t["target_id"], t["case_id"]
        if tid in bgr_ids:
            errors.append(f"{bdir.name}: duplicate BGR target_id {tid!r}")
        bgr_ids.add(tid)
        bgr_cases.add(cid)
        mc = man_by_case.get(cid)
        if mc is None:
            errors.append(f"{bdir.name}: BGR {tid} references unknown case {cid!r}")
            continue
        ia, ib = int(t["a"]), int(t["b"])
        n = int(mc["n_chunks"])
        if not (0 <= ia < ib < n) or (ib - ia) < 2:
            errors.append(f"{bdir.name}: BGR {tid} invalid chunk pair ({ia}, {ib}) for n_chunks={n}")
            continue
        loc = str(t["location"]).lower()
        sa = mc["chunks"][ia]["scene_setting"].lower()
        sb = mc["chunks"][ib]["scene_setting"].lower()
        if loc not in sa or loc not in sb:
            errors.append(f"{bdir.name}: BGR {tid} location {t['location']!r} not in both chunk scene_settings")

    if expected_bgr_cases is not None and len(bgr_cases) != expected_bgr_cases:
        errors.append(f"{bdir.name}: BGR unique cases {len(bgr_cases)} != expected {expected_bgr_cases}")

    sbr_ids = set()
    sbr_cases = set()
    for i, t in enumerate(sbr_rows):
        for req in ("target_id", "case_id", "subject", "tier", "a", "b", "absent"):
            if req not in t:
                errors.append(f"{bdir.name}: SBR row {i} missing key {req!r}")
        tid, cid = t["target_id"], t["case_id"]
        if tid in sbr_ids:
            errors.append(f"{bdir.name}: duplicate SBR target_id {tid!r}")
        sbr_ids.add(tid)
        sbr_cases.add(cid)
        mc = man_by_case.get(cid)
        if mc is None:
            errors.append(f"{bdir.name}: SBR {tid} references unknown case {cid!r}")
            continue
        subj = int(t["subject"])
        ia, ib = int(t["a"]["chunk_index"]), int(t["b"]["chunk_index"])
        sa_idx, sb_idx = int(t["a"]["shot"]), int(t["b"]["shot"])
        n = int(mc["n_chunks"])
        if not (0 <= ia < ib < n):
            errors.append(f"{bdir.name}: SBR {tid} invalid chunk pair ({ia}, {ib}) for n_chunks={n}")
            continue
        shots_a = mc["chunks"][ia]["shots"]
        shots_b = mc["chunks"][ib]["shots"]
        if not (0 <= sa_idx < len(shots_a)) or not (0 <= sb_idx < len(shots_b)):
            errors.append(f"{bdir.name}: SBR {tid} shot index out of range")
            continue
        tags_a = _subject_tags(shots_a[sa_idx]["text"])
        tags_b = _subject_tags(shots_b[sb_idx]["text"])
        if tags_a != sorted(t["a"]["subjects"]) or tags_b != sorted(t["b"]["subjects"]):
            errors.append(f"{bdir.name}: SBR {tid} shot subjects mismatch manifest tags")
        if subj not in tags_a or subj not in tags_b:
            errors.append(f"{bdir.name}: SBR {tid} subject {subj} not present in both shots")
        expected_tier = 2 - ((len(tags_a) == 1) + (len(tags_b) == 1))
        if int(t["tier"]) != expected_tier:
            errors.append(f"{bdir.name}: SBR {tid} tier {t['tier']} != expected {expected_tier}")
        absent = [int(x) for x in t["absent"]]
        if not absent:
            errors.append(f"{bdir.name}: SBR {tid} has empty absent list")
        for k in absent:
            if not (ia < k < ib):
                errors.append(f"{bdir.name}: SBR {tid} absent chunk {k} not strictly between {ia} and {ib}")
                continue
            present_k = {s for sh in mc["chunks"][k]["shots"] for s in _subject_tags(sh["text"])}
            if subj in present_k:
                errors.append(f"{bdir.name}: SBR {tid} subject {subj} appears in supposedly absent chunk {k}")

    if expected_sbr_cases is not None and len(sbr_cases) != expected_sbr_cases:
        errors.append(f"{bdir.name}: SBR unique cases {len(sbr_cases)} != expected {expected_sbr_cases}")

    stats["bgr_targets"] = len(bgr_rows)
    stats["bgr_cases"] = len(bgr_cases)
    stats["sbr_targets"] = len(sbr_rows)
    stats["sbr_cases"] = len(sbr_cases)

    if bgr_rows and "meta" in bgr_rows[0]:
        stats["bgr_buckets"] = dict(sorted(Counter(r["meta"]["bucket"] for r in bgr_rows).items()))
    if sbr_rows and "meta" in sbr_rows[0]:
        stats["sbr_buckets"] = dict(sorted(Counter(r["meta"]["bucket"] for r in sbr_rows).items()))
        stats["sbr_designed"] = sum(1 for r in sbr_rows if r["meta"]["designed"] and not r["meta"]["control"])
        stats["sbr_control"] = sum(1 for r in sbr_rows if r["meta"]["control"])
    return stats


def validate_bench30(bdir: Path) -> Tuple[dict, List[str]]:
    errors: List[str] = []
    manifest = _validate_manifest_checksums(bdir, errors)
    man_by_case, summary = _validate_csv_and_manifest(
        bdir, expected_cases=EXPECTED_BENCH30_CASES, expected_rows=300, errors=errors
    )
    tstats = _validate_targets(
        bdir,
        man_by_case,
        expected_bgr=30,
        expected_sbr=52,
        errors=errors,
        expected_bgr_cases=10,
        expected_sbr_cases=11,
    )
    summary.update(tstats)
    if manifest and "counts" in manifest:
        if manifest["counts"].get("shots") != summary.get("shots"):
            errors.append("cinelong_bench_30: MANIFEST.json counts.shots mismatch")
        if manifest["counts"].get("dialogue_lines") != summary.get("dialogue_lines"):
            errors.append("cinelong_bench_30: MANIFEST.json counts.dialogue_lines mismatch")
    return summary, errors


def validate_longer15(bdir: Path) -> Tuple[dict, List[str]]:
    errors: List[str] = []
    manifest = _validate_manifest_checksums(bdir, errors)
    man_by_case, summary = _validate_csv_and_manifest(
        bdir, expected_cases=EXPECTED_LONGER15_CASES, expected_rows=350, errors=errors
    )

    # Check chunk-length distribution (5 x 30 + 10 x 20)
    for cid, mc in man_by_case.items():
        exp_n = 30 if cid in EXPECTED_LONGER15_30CHUNK else 20
        if int(mc["n_chunks"]) != exp_n:
            errors.append(f"cinelong_longer_15: {cid} n_chunks={mc['n_chunks']} != expected {exp_n}")

    # Check per-case registries and validation records
    cases_dir = bdir / "cases"
    domains: Counter = Counter()
    for cid in EXPECTED_LONGER15_CASES:
        cdir = cases_dir / cid
        for fn in ("script_meta.json", "registry.json", "validation.json"):
            if not (cdir / fn).is_file():
                errors.append(f"cinelong_longer_15: missing cases/{cid}/{fn}")
        if not all((cdir / fn).is_file() for fn in ("script_meta.json", "registry.json", "validation.json")):
            continue
        sm = json.loads((cdir / "script_meta.json").read_text(encoding="utf-8"))
        reg = json.loads((cdir / "registry.json").read_text(encoding="utf-8"))
        val = json.loads((cdir / "validation.json").read_text(encoding="utf-8"))
        domains[sm["domain"]] += 1
        if not val.get("ok") or val.get("n_errors") != 0 or val.get("n_warnings") != 0:
            errors.append(
                f"cinelong_longer_15: {cid} validation.json failed "
                f"(ok={val.get('ok')}, errors={val.get('n_errors')}, warnings={val.get('n_warnings')})"
            )
        if cid in man_by_case:
            n = int(man_by_case[cid]["n_chunks"])
            if int(sm["n_chunks"]) != n or int(reg["n_chunks"]) != n:
                errors.append(f"cinelong_longer_15: {cid} n_chunks mismatch across manifest/script_meta/registry")

    if set(domains.keys()) != EXPECTED_LONGER15_DOMAINS or any(v != 3 for v in domains.values()):
        errors.append(f"cinelong_longer_15: domain distribution invalid: {dict(domains)}")
    summary["domains"] = dict(sorted(domains.items()))

    if not (bdir / "select_targets.py").is_file():
        errors.append("cinelong_longer_15: missing select_targets.py")

    tstats = _validate_targets(
        bdir,
        man_by_case,
        expected_bgr=35,
        expected_sbr=95,
        errors=errors,
        expected_bgr_cases=15,
        expected_sbr_cases=15,
    )
    summary.update(tstats)

    if tstats.get("bgr_buckets") != {"beyond_horizon": 20, "within_horizon": 15}:
        errors.append(f"cinelong_longer_15: unexpected BGR buckets: {tstats.get('bgr_buckets')}")
    if tstats.get("sbr_buckets") != {"beyond_horizon": 55, "control": 15, "within_horizon": 25}:
        errors.append(f"cinelong_longer_15: unexpected SBR buckets: {tstats.get('sbr_buckets')}")
    if tstats.get("sbr_designed") != 80 or tstats.get("sbr_control") != 15:
        errors.append(
            f"cinelong_longer_15: unexpected SBR designed/control split: "
            f"{tstats.get('sbr_designed')}/{tstats.get('sbr_control')}"
        )

    if manifest and "counts" in manifest:
        if manifest["counts"].get("shots") != summary.get("shots"):
            errors.append("cinelong_longer_15: MANIFEST.json counts.shots mismatch")
        if manifest["counts"].get("dialogue_lines") != summary.get("dialogue_lines"):
            errors.append("cinelong_longer_15: MANIFEST.json counts.dialogue_lines mismatch")

    return summary, errors


def validate_all(benchmarks_root: Path = DEFAULT_BENCHMARKS_ROOT, target: str = "all") -> dict:
    """Validate selected benchmark suites and return structured report dict."""
    benchmarks_root = Path(benchmarks_root)
    errors: List[str] = []
    report: dict = {"benchmarks_root": str(benchmarks_root), "suites": {}, "hygiene": {}}

    lic = benchmarks_root / "LICENSE"
    if not lic.is_file() or "CC BY-NC-SA 4.0" not in lic.read_text(encoding="utf-8"):
        errors.append("benchmarks/LICENSE missing or does not reference CC BY-NC-SA 4.0")
    top_readme = benchmarks_root / "README.md"
    if not top_readme.is_file() or not top_readme.read_text(encoding="utf-8").strip():
        errors.append("benchmarks/README.md missing or empty")

    if target in ("all", "cinelong_bench_30"):
        s30, e30 = validate_bench30(benchmarks_root / "cinelong_bench_30")
        report["suites"]["cinelong_bench_30"] = s30
        errors.extend(e30)

    if target in ("all", "cinelong_longer_15"):
        s15, e15 = validate_longer15(benchmarks_root / "cinelong_longer_15")
        report["suites"]["cinelong_longer_15"] = s15
        errors.extend(e15)

    scanned, hyg_errors = check_tree_hygiene(benchmarks_root)
    report["hygiene"] = {"files_scanned": scanned, "violations": len(hyg_errors)}
    errors.extend(hyg_errors)

    report["ok"] = len(errors) == 0
    report["n_errors"] = len(errors)
    report["errors"] = errors
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate CineLong benchmark suites (schema, SHA-256, integrity, hygiene).")
    ap.add_argument("--benchmarks-root", type=Path, default=DEFAULT_BENCHMARKS_ROOT, help="Path to benchmarks/ directory")
    ap.add_argument(
        "--benchmark",
        choices=("all", "cinelong_bench_30", "cinelong_longer_15"),
        default="all",
        help="Which benchmark suite to validate (default: all)",
    )
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = ap.parse_args(argv)

    report = validate_all(args.benchmarks_root, target=args.benchmark)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"[validate_benchmarks] {status} (errors={report['n_errors']}, hygiene_scanned={report['hygiene']['files_scanned']}, hygiene_violations={report['hygiene']['violations']})")
        for name, stats in report["suites"].items():
            print(f"  {name}: {json.dumps(stats, ensure_ascii=False)}")
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

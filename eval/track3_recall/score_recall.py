"""Track 3.2 — BGR and SBR VLM scoring, horizon bucketing, and coverage reporting."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.io import atomic_json, file_sha256, fnum, read_jsonl, stable_hash, write_jsonl
from ..common.stats import bootstrap_ci
from ..common.vlm_client import VLMClient, VLMError

DIMS = {
    "bgr": ("layout", "props", "lighting", "palette"),
    "sbr": ("face", "hair", "outfit", "body"),
}
NULLABLE_SBR = {"face", "hair", "outfit", "body"}


def extract_json_object(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise ValueError("No JSON object in VLM response")
        return json.loads(m.group(0))


def validate_recall_response(task: str, d: dict) -> dict:
    """Validate BGR (scene_return_v1) or SBR (subject_v2) JSON output."""
    if task not in DIMS:
        raise ValueError(f"Unsupported task: {task}")

    def _score(key: str) -> Optional[int]:
        v = d.get(key)
        if v is None and task == "sbr" and key in NULLABLE_SBR:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (1 <= v <= 5):
            raise ValueError(f"{key}={v!r} is not a 1-5 score")
        return int(round(v))

    out = {k: _score(k) for k in (*DIMS[task], "overall")}
    out["reason"] = str(d.get("reason", ""))
    if task == "bgr":
        out["overall_final"] = out["overall"]
    else:
        for k in ("found_a", "found_b"):
            if not isinstance(d.get(k), bool):
                raise ValueError(f"{k}={d.get(k)!r} is not a bool")
            out[k] = d[k]
        out["locate_confidence"] = str(d.get("locate_confidence", ""))
        out["face_clear"] = d["face_clear"] if isinstance(d.get("face_clear"), bool) else None
        out["overall_final"] = out["overall"] if (out["found_a"] and out["found_b"]) else 1
    return out


def _build_request_content(req: dict, output_dir: Path, client: VLMClient) -> List[dict]:
    content: List[dict] = [{"type": "text", "text": req["prompt"]}]
    for part in req["parts"]:
        if part["type"] == "text":
            content.append({"type": "text", "text": part["text"]})
        else:
            media_path = output_dir / part["path"]
            if part["kind"] == "video":
                content.extend(client.build_video_parts(media_path))
            else:
                content.append(client.build_image_part(media_path))
    return content


def _load_cached(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (json.JSONDecodeError, OSError):
        return None


def _summarize_subset(items: List[dict], *, metric: str, pair_id: str) -> dict:
    """Compute case-equal-weighted mean + 95% bootstrap CI and item mean."""
    if not items:
        return {
            "case_mean": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "item_mean": None,
            "n_scored": 0,
            "n_cases": 0,
        }
    by_case: Dict[str, List[float]] = defaultdict(list)
    for it in items:
        by_case[it["case_id"]].append(float(it["overall_final"]))
    case_means = [float(np.mean(vs)) for _, vs in sorted(by_case.items())]
    mean_v, lo, hi = bootstrap_ci(case_means, metric=metric, pair_id=pair_id)
    item_mean = float(np.mean([float(it["overall_final"]) for it in items]))
    return {
        "case_mean": fnum(mean_v),
        "ci95_lo": fnum(lo),
        "ci95_hi": fnum(hi),
        "item_mean": fnum(item_mean),
        "n_scored": len(items),
        "n_cases": len(case_means),
    }


def score_task(
    task: str,
    output_dir: Path,
    client: VLMClient,
    *,
    benchmark: str = "bench30",
    repeats: int = 1,
    workers: int = 8,
    parse_retries: int = 2,
    prep_task_summary: Optional[dict] = None,
) -> Tuple[List[dict], Dict[str, float], dict]:
    """Score all prepared requests for ``task`` (``bgr`` or ``sbr``) with per-target caching."""
    reqs = read_jsonl(output_dir / "requests" / f"{task}.jsonl")
    raw_dir = output_dir / "raw" / task
    raw_dir.mkdir(parents=True, exist_ok=True)

    media_sha_cache: Dict[str, str] = {}

    def _ordered_media_digests(media_paths: Sequence[str]) -> List[str]:
        digests: List[str] = []
        for rel in media_paths:
            if rel not in media_sha_cache:
                full = output_dir / rel
                media_sha_cache[rel] = file_sha256(full) if full.is_file() else "missing"
            digests.append(f"{rel}:{media_sha_cache[rel]}")
        return digests

    expected_keys: Dict[Tuple[str, int], str] = {}
    jobs: List[Tuple[dict, int, str, Path, List[str]]] = []
    for req in reqs:
        media_paths = [p["path"] for p in req["parts"] if p["type"] == "media"]
        media_digests = _ordered_media_digests(media_paths)
        for rep in range(repeats):
            cache_key = stable_hash(
                req["prompt"],
                *media_digests,
                client.model,
                client.video_format,
                client.frame_fps,
                client.temperature,
                client.max_tokens,
                rep,
                n=16,
            )
            expected_keys[(req["request_id"], rep)] = cache_key
            raw_path = raw_dir / f"{req['request_id']}__r{rep}.json"
            old = _load_cached(raw_path)
            if old and old.get("cache_key") == cache_key and old.get("ok"):
                continue
            jobs.append((req, rep, cache_key, raw_path, media_paths))

    def _run_one(job: Tuple[dict, int, str, Path, List[str]]) -> None:
        req, rep, cache_key, raw_path, media_paths = job
        rec: dict = {
            "cache_key": cache_key,
            "request_id": req["request_id"],
            "task": task,
            "target_id": req["target_id"],
            "case_id": req["case_id"],
            "repeat": rep,
            "model": client.model,
            "ok": False,
            "answers": [],
            "error": None,
        }
        missing = [m for m in media_paths if not (output_dir / m).is_file()]
        if missing:
            rec["error"] = f"missing_media: {missing[:3]}"
        else:
            content = _build_request_content(req, output_dir, client)
            for _ in range(1 + parse_retries):
                try:
                    ans = client.complete(content)
                except VLMError as exc:
                    rec["error"] = str(exc)
                    break
                rec["answers"].append(
                    {
                        "text": ans["text"],
                        "finish_reason": ans.get("finish_reason"),
                        "usage": ans.get("usage") or {},
                        "model": ans.get("model"),
                        "latency_sec": ans.get("latency_sec"),
                    }
                )
                try:
                    rec["parsed"] = validate_recall_response(task, extract_json_object(ans["text"]))
                    rec["ok"] = True
                    rec["error"] = None
                    break
                except (ValueError, json.JSONDecodeError) as exc:
                    rec["error"] = f"parse_error: {exc}"
        rec["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_json(raw_path, rec)

    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                fut.result()

    # Collect parsed scores matching current requests and current cache keys
    score_rows: List[dict] = []
    by_target: Dict[str, List[dict]] = defaultdict(list)
    for req in reqs:
        for rep in range(repeats):
            raw_path = raw_dir / f"{req['request_id']}__r{rep}.json"
            rec = _load_cached(raw_path)
            if not rec or rec.get("cache_key") != expected_keys.get((req["request_id"], rep)):
                continue
            row = {
                "request_id": req["request_id"],
                "task": task,
                "target_id": req["target_id"],
                "case_id": req["case_id"],
                "repeat": rep,
                "ok": bool(rec.get("ok")),
                "meta": req.get("meta") or {},
                "error": rec.get("error"),
            }
            if rec.get("ok") and isinstance(rec.get("parsed"), dict):
                row.update(rec["parsed"])
                by_target[req["target_id"]].append(row)
            score_rows.append(row)

    write_jsonl(output_dir / "scores" / f"{task}.jsonl", score_rows)

    # Merge repeats per target
    merged_items: List[dict] = []
    for req in reqs:
        rs = by_target.get(req["target_id"])
        if not rs:
            continue
        merged_items.append(
            {
                "target_id": req["target_id"],
                "case_id": req["case_id"],
                "meta": req.get("meta") or {},
                "n_repeats": len(rs),
                "overall_final": float(np.mean([float(r["overall_final"]) for r in rs])),
            }
        )

    headline_items = [it for it in merged_items if not (it["meta"].get("control") is True)]
    control_items = [it for it in merged_items if it["meta"].get("control") is True]

    headline_by_case: Dict[str, List[float]] = defaultdict(list)
    for it in headline_items:
        headline_by_case[it["case_id"]].append(float(it["overall_final"]))
    per_case_scores = {cid: round(float(np.mean(vs)), 4) for cid, vs in sorted(headline_by_case.items())}

    n_targets_total = (
        prep_task_summary.get("n_targets_headline", prep_task_summary.get("n_targets", len(reqs)))
        if prep_task_summary
        else sum(1 for r in reqs if not (r.get("meta") or {}).get("control"))
    )
    n_prepared_headline = sum(1 for r in reqs if not (r.get("meta") or {}).get("control"))

    buckets: Dict[str, dict] = {}
    for bucket_name in ("within_horizon", "beyond_horizon"):
        b_items = [it for it in headline_items if it["meta"].get("bucket") == bucket_name]
        b_expected = sum(
            1
            for r in reqs
            if not (r.get("meta") or {}).get("control") and (r.get("meta") or {}).get("bucket") == bucket_name
        )
        if b_items or b_expected:
            buckets[bucket_name] = {
                **_summarize_subset(b_items, metric=f"{task}_{bucket_name}", pair_id=f"track3:{benchmark}"),
                "n_prepared": b_expected,
            }

    if control_items or any((r.get("meta") or {}).get("control") for r in reqs):
        c_expected = sum(1 for r in reqs if (r.get("meta") or {}).get("control"))
        buckets["control"] = {
            **_summarize_subset(control_items, metric=f"{task}_control", pair_id=f"track3:{benchmark}"),
            "n_prepared": c_expected,
        }

    task_summary = {
        "task": task,
        "headline": _summarize_subset(headline_items, metric=task, pair_id=f"track3:{benchmark}"),
        "coverage": {
            "n_scored": len(headline_items),
            "n_prepared": n_prepared_headline,
            "n_targets": n_targets_total,
            "n_failed": max(0, n_prepared_headline - len(headline_items)),
            "n_skipped_prep": max(0, n_targets_total - n_prepared_headline),
            "coverage_ratio": fnum(len(headline_items) / n_targets_total) if n_targets_total > 0 else None,
        },
        "buckets": buckets,
    }
    return score_rows, per_case_scores, task_summary

"""Track 2.2 — S-MLLM (MLLM-judged Script Semantics).

Re-encodes chunks at 6 fps / 384 px width with audio, evaluates chunks 1..N-1
(skipping chunk 0, matching the paper protocol), caches raw responses for
lossless resume, and reports missing/failed chunks explicitly without silent
imputation.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..common.io import atomic_json, file_sha256, fnum, stable_hash, write_jsonl
from ..common.manifest import Case, Chunk
from ..common.paths import ffmpeg_bin
from ..common.timeline import ModelTimeline
from ..common.vlm_client import VLMClient, VLMError

SCRIPT_JUDGE_PROMPT = """You are a blinded evaluator of one generated multi-shot video chunk.
Judge only visible high-level script semantics: people/actions/relations/scenes/props and semantic shot order.
Do not score face identity, voice identity, exact cut timing, boundary smoothness, verbatim dialogue,
millisecond AV sync, or fine-grained sound-effect match. The requirements are claims to verify, not facts.
Return one JSON object, without markdown, with integer global_script_response_score 1..5, score_reason,
requirements (each: id, verdict in satisfied/partial/failed/uncertain/not_applicable, observed_times_sec,
evidence), missing_shot_ids, uncertain_requirement_ids, failure_tags, and technical_error (null unless media failed).

Frozen requirements:
{requirements}
"""

ALLOWED_VERDICTS = {"satisfied", "partial", "failed", "uncertain", "not_applicable"}


def strip_json_fence(text: str) -> str:
    val = (text or "").strip()
    val = re.sub(r"^```(?:json)?\s*|\s*```$", "", val)
    return val.strip()


def extract_json_object(text: str) -> dict:
    cleaned = strip_json_fence(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.S)
        if not m:
            raise ValueError("No JSON object found in VLM response")
        return json.loads(m.group(0))


def _has_technical_error(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("", "null", "none")
    return True


def validate_smllm_response(parsed: dict) -> dict:
    required = {"global_script_response_score", "score_reason", "requirements", "technical_error"}
    missing = required - set(parsed.keys())
    if missing:
        raise ValueError(f"Missing required JSON fields: {sorted(missing)}")
    if _has_technical_error(parsed.get("technical_error")):
        raise ValueError(f"VLM reported technical_error: {parsed.get('technical_error')!r}")
    score = parsed["global_script_response_score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not (1 <= score <= 5):
        raise ValueError(f"global_script_response_score must be integer 1..5, got {score!r}")
    if not isinstance(parsed["requirements"], list):
        raise ValueError("requirements must be a JSON list")
    for item in parsed["requirements"]:
        if not isinstance(item, dict) or item.get("verdict") not in ALLOWED_VERDICTS:
            raise ValueError(f"Invalid requirement verdict: {item!r}")
    out = dict(parsed)
    out["global_script_response_score"] = int(round(score))
    out["technical_error"] = None
    return out


def chunk_requirements_payload(ch: Chunk) -> dict:
    """Build frozen requirement JSON payload from a manifest Chunk."""
    subjects = [{"prompt_subject": int(k), "description": v} for k, v in sorted(ch.subjects.items(), key=lambda kv: int(kv[0]))]
    shots = [
        {
            "shot_id": sh.index + 1,
            "start_sec": round(sh.start_sec, 3),
            "text": sh.text,
            "subjects": sh.subjects,
        }
        for sh in ch.shots
    ]
    dialogue = [str(d.get("text", "")).strip() for d in ch.dialogue_lines if d.get("text")]
    sound_parts = [p.strip() for p in (ch.overall_soundscape, ch.non_diegetic_music) if p and p.strip()]
    return {
        "subjects": subjects,
        "shots": shots,
        "dialogue": dialogue,
        "sound_requirements": " ".join(sound_parts),
    }


def encode_chunk_proxy(
    tl: ModelTimeline,
    chunk_index: int,
    dst: Path,
    *,
    fps: int = 6,
    width: int = 384,
    ffmpeg: Optional[str] = None,
) -> Path:
    """Re-encode chunk ``chunk_index`` at 6 fps, 384 px width with audio."""
    dst = Path(dst)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.tmp.mp4")

    chunk_mp4 = tl.chunk_video_path(chunk_index)
    if chunk_mp4 is not None:
        cmd = [
            ffmpeg or ffmpeg_bin(),
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(chunk_mp4),
            "-vf",
            f"fps={fps},scale={width}:-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "31",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    else:
        span = tl.chunk_span(chunk_index)
        if span is None:
            raise ValueError(f"[{tl.case_id}] Chunk {chunk_index} missing from timeline")
        t0, t1 = span
        cmd = [
            ffmpeg or ffmpeg_bin(),
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{t0:.4f}",
            "-i",
            str(tl.video),
            "-t",
            f"{t1 - t0:.4f}",
            "-vf",
            f"fps={fps},scale={width}:-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "31",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    subprocess.run(cmd, check=True, capture_output=True)
    tmp.replace(dst)
    return dst


def _load_cached(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (json.JSONDecodeError, OSError):
        return None


def score_smllm_cases(
    cases: List[Case],
    timelines: Dict[str, ModelTimeline],
    client: VLMClient,
    output_dir: Path,
    *,
    workers: int = 4,
    parse_retries: int = 2,
    proxy_fps: int = 6,
    proxy_width: int = 384,
) -> Tuple[List[dict], List[dict], dict]:
    """Run S-MLLM judge across chunks 1..N-1 of all cases with lossless per-chunk caching."""
    proxy_dir = output_dir / "smllm_proxies"
    raw_dir = output_dir / "smllm_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[Case, Chunk, ModelTimeline]] = []
    for case in cases:
        tl = timelines.get(case.case_id)
        if tl is None:
            continue
        for ch in case.chunks:
            if ch.chunk_index == 0:
                continue  # Chunk 0 skipped per paper protocol.
            if not tl.has_chunk(ch.chunk_index):
                continue
            jobs.append((case, ch, tl))

    # Pre-compute source video SHA-256 digests once per unique file before spawning workers so
    # proxy paths & response caches automatically invalidate on regenerated rollouts.
    src_sha_cache: Dict[Path, str] = {}
    for _, ch, tl in jobs:
        src_path = tl.chunk_video_path(ch.chunk_index) or tl.video
        resolved = Path(src_path).resolve()
        if resolved not in src_sha_cache:
            src_sha_cache[resolved] = file_sha256(resolved, n=16)

    def _src_sha(path: Path) -> str:
        resolved = Path(path).resolve()
        return src_sha_cache[resolved]

    def _run_one(item: Tuple[Case, Chunk, ModelTimeline]) -> dict:
        case, ch, tl = item
        chunk_mp4 = tl.chunk_video_path(ch.chunk_index)
        if chunk_mp4 is not None:
            proxy_sig = stable_hash("chunk_mp4", _src_sha(chunk_mp4), proxy_fps, proxy_width, n=10)
        else:
            span = tl.chunk_span(ch.chunk_index)
            if span is None:
                raise ValueError(f"[{tl.case_id}] Chunk {ch.chunk_index} missing from timeline")
            proxy_sig = stable_hash(
                "stitched", _src_sha(tl.video), f"{span[0]:.4f}", f"{span[1]:.4f}", proxy_fps, proxy_width, n=10
            )
        proxy = encode_chunk_proxy(
            tl,
            ch.chunk_index,
            proxy_dir / case.case_id / f"chunk_{ch.chunk_index:02d}_{proxy_sig}_proxy.mp4",
            fps=proxy_fps,
            width=proxy_width,
        )
        proxy_sha = file_sha256(proxy)
        req_payload = chunk_requirements_payload(ch)
        prompt = SCRIPT_JUDGE_PROMPT.format(requirements=json.dumps(req_payload, ensure_ascii=False))
        cache_key = stable_hash(
            prompt,
            proxy_sha,
            client.model,
            client.video_format,
            client.frame_fps,
            client.temperature,
            client.max_tokens,
            n=16,
        )
        raw_path = raw_dir / f"{case.case_id}__c{ch.chunk_index:02d}.json"
        cached = _load_cached(raw_path)
        if (
            cached
            and cached.get("cache_key") == cache_key
            and cached.get("ok")
            and not _has_technical_error((cached.get("parsed") or {}).get("technical_error"))
        ):
            return cached

        content = [*client.build_video_parts(proxy), {"type": "text", "text": prompt}]
        rec: dict = {
            "cache_key": cache_key,
            "case_id": case.case_id,
            "chunk_index": ch.chunk_index,
            "model": client.model,
            "ok": False,
            "score": None,
            "answers": [],
            "error": None,
        }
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
                parsed = validate_smllm_response(extract_json_object(ans["text"]))
                rec["parsed"] = parsed
                rec["score"] = int(parsed["global_script_response_score"])
                rec["ok"] = True
                rec["error"] = None
                break
            except (ValueError, json.JSONDecodeError) as exc:
                rec["error"] = f"parse_error: {exc}"

        rec["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_json(raw_path, rec)
        return rec

    chunk_rows: List[dict] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(_run_one, j): j for j in jobs}
            for fut in as_completed(futs):
                case, ch, _ = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = {
                        "case_id": case.case_id,
                        "chunk_index": ch.chunk_index,
                        "model": client.model,
                        "ok": False,
                        "score": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                chunk_rows.append(
                    {
                        "case_id": rec["case_id"],
                        "chunk_index": rec["chunk_index"],
                        "model": rec.get("model"),
                        "ok": bool(rec.get("ok")),
                        "smllm": rec.get("score"),
                        "error": rec.get("error"),
                    }
                )

    chunk_rows.sort(key=lambda r: (r["case_id"], r["chunk_index"]))

    by_case: Dict[str, List[dict]] = {}
    for row in chunk_rows:
        by_case.setdefault(row["case_id"], []).append(row)

    case_rows: List[dict] = []
    missing_chunks: List[dict] = []
    for case in cases:
        if case.case_id not in timelines:
            continue
        expected_indices = [ch.chunk_index for ch in case.chunks if ch.chunk_index >= 1]
        rows = by_case.get(case.case_id, [])
        ok_scores = [float(r["smllm"]) for r in rows if r["ok"] and isinstance(r.get("smllm"), (int, float))]
        ok_idx = {r["chunk_index"] for r in rows if r["ok"]}
        miss = [k for k in expected_indices if k not in ok_idx]
        for k in miss:
            err = next((r.get("error") for r in rows if r["chunk_index"] == k), "chunk_missing")
            missing_chunks.append({"case_id": case.case_id, "chunk_index": k, "reason": err})
        case_rows.append(
            {
                "case_id": case.case_id,
                "n_expected": len(expected_indices),
                "n_scored": len(ok_scores),
                "n_missing": len(miss),
                "smllm": fnum(float(np.mean(ok_scores))) if ok_scores else None,
            }
        )

    coverage = {
        "n_expected_chunks": sum(r["n_expected"] for r in case_rows),
        "n_scored_chunks": sum(r["n_scored"] for r in case_rows),
        "n_missing_chunks": len(missing_chunks),
        "missing_chunks": missing_chunks,
    }
    write_jsonl(output_dir / "smllm.chunk.jsonl", chunk_rows)
    write_jsonl(output_dir / "smllm.case.jsonl", case_rows)
    return chunk_rows, case_rows, coverage

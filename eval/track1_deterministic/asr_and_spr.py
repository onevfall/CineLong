"""Track 1.2 — Whisper ASR transcription and Speech Recall (SPR).

Improvements over legacy evaluation code:
  - Supports configurable Whisper backbone via ``--whisper-model``
    (``whisper-large-v3-turbo`` or ``whisper-large-v3``, or a custom path / HF ID).
  - Explicit language resolution from manifest dialogue ``lang`` tags and
    ``case.quota_lang``, with configurable ``--default-lang en`` (eliminating
    silent ``zh`` fallback on unlabeled English dialogue).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..common.io import fnum
from ..common.manifest import Case, Chunk
from ..common.media import extract_audio, load_wav
from ..common.paths import resolve_model_path
from ..common.timeline import ModelTimeline

_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_CHAR_LANGS = {"zh", "yue", "ja", "th"}
_LANG_MAP = {
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "yue",
    "thai": "th",
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
    "vietnamese": "vi",
    "indonesian": "id",
    "malay": "ms",
    "spanish": "es",
    "french": "fr",
    "german": "de",
}

WHISPER_MODEL_KEYS = {
    "whisper-large-v3-turbo": "whisper_large_v3_turbo",
    "whisper_large_v3_turbo": "whisper_large_v3_turbo",
    "openai/whisper-large-v3-turbo": "whisper_large_v3_turbo",
    "whisper-large-v3": "whisper_large_v3",
    "whisper_large_v3": "whisper_large_v3",
    "openai/whisper-large-v3": "whisper_large_v3",
}


def normalize_text(text: str) -> str:
    """Normalize text for CJK character comparison and speaker alignment."""
    s = unicodedata.normalize("NFKC", text or "")
    try:
        from zhconv import convert

        s = convert(s, "zh-cn")
    except Exception:
        pass
    s = _PUNCT_RE.sub("", s)
    return s.lower()


def _normalize_lang_code(raw: str) -> Optional[str]:
    code = str(raw or "").strip().lower()
    if not code:
        return None
    if code in _LANG_MAP:
        return _LANG_MAP[code]
    if len(code) == 2 and code.isalpha():
        return code
    return None


def resolve_chunk_language(ch: Chunk, case: Optional[Case] = None, default_lang: str = "en") -> str:
    """Resolve Whisper language code from dialogue ``lang`` tags -> ``case.quota_lang`` -> ``default_lang``."""
    for d in ch.dialogue_lines:
        resolved = _normalize_lang_code(d.get("lang", ""))
        if resolved:
            return resolved
    if case is not None:
        resolved = _normalize_lang_code(case.quota_lang)
        if resolved:
            return resolved
    resolved_default = _normalize_lang_code(default_lang)
    return resolved_default or "en"


def tokenize_for_recall(text: str, lang: str) -> List[str]:
    if lang in _CHAR_LANGS:
        return list(normalize_text(text))
    cleaned = re.sub(r"[^\w\s']", " ", (text or "").lower())
    return cleaned.split()


def _levenshtein_hits(ref: List[str], hyp: List[str]) -> int:
    """Exact token alignment hits via edit distance when jiwer is unavailable."""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    hits = 0
    i, j = n, m
    while i > 0 and j > 0:
        cost = 0 if ref[i - 1] == hyp[j - 1] else 1
        if dp[i, j] == dp[i - 1, j - 1] + cost:
            if cost == 0:
                hits += 1
            i -= 1
            j -= 1
        elif dp[i, j] == dp[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return hits


def recall_tokens(ref: str, hyp: str, lang: str = "en") -> Tuple[int, int]:
    """Return ``(hits, n_ref_tokens)`` via jiwer word/char alignment (or exact DP fallback)."""
    r_toks = tokenize_for_recall(ref, lang)
    h_toks = tokenize_for_recall(hyp, lang)
    if not r_toks:
        return 0, 0
    if not h_toks:
        return 0, len(r_toks)
    try:
        import jiwer

        if lang in _CHAR_LANGS:
            m = jiwer.process_characters("".join(r_toks), "".join(h_toks))
        else:
            m = jiwer.process_words(" ".join(r_toks), " ".join(h_toks))
        return int(m.hits), len(r_toks)
    except ImportError:
        return _levenshtein_hits(r_toks, h_toks), len(r_toks)


class WhisperASR:
    """Whisper speech recognizer supporting both ``whisper-large-v3-turbo`` and ``whisper-large-v3``."""

    def __init__(
        self,
        device: str = "cuda",
        whisper_model: str = "whisper-large-v3-turbo",
        models_dir: Optional[str | Path] = None,
        allow_hf_fallback: bool = True,
    ):
        import torch
        from transformers import pipeline

        if whisper_model in WHISPER_MODEL_KEYS:
            model_ref = resolve_model_path(
                WHISPER_MODEL_KEYS[whisper_model],
                models_dir=models_dir,
                allow_hf_fallback=allow_hf_fallback,
            )
        else:
            model_ref = Path(whisper_model) if Path(whisper_model).exists() else whisper_model

        self.model_ref = str(model_ref)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_ref,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            device=0 if device.startswith("cuda") else -1,
            chunk_length_s=30,
            batch_size=8,
        )

    def transcribe(self, audio: np.ndarray, sr: int, language: str = "en") -> List[dict]:
        """Return ``[{'start', 'end', 'text'}]`` with timestamps relative to ``audio``."""
        if len(audio) < sr // 2:
            return []
        out = self.pipe(
            {"raw": audio.astype(np.float32), "sampling_rate": sr},
            return_timestamps=True,
            generate_kwargs={"language": language, "task": "transcribe"},
        )
        segs: List[dict] = []
        for chunk in out.get("chunks", []):
            s, e = chunk.get("timestamp") or (None, None)
            segs.append(
                {
                    "start": float(s) if s is not None else None,
                    "end": float(e) if e is not None else None,
                    "text": str(chunk.get("text") or "").strip(),
                }
            )
        if not segs and str(out.get("text") or "").strip():
            segs.append({"start": 0.0, "end": len(audio) / float(sr), "text": str(out["text"]).strip()})
        return segs


def evaluate_asr_case(
    case: Case,
    tl: ModelTimeline,
    asr: WhisperASR,
    *,
    default_lang: str = "en",
    audio_fn: Callable[[Path], Optional[Path]] = extract_audio,
) -> Tuple[List[dict], dict]:
    """Transcribe all chunks of ``case`` and record timestamped ASR segments."""
    wav = audio_fn(tl.video)
    if wav is None:
        return [], {"case_id": case.case_id, "audio": False, "n_chunks_eval": 0, "n_dialogue_chunks": 0}
    x, sr = load_wav(wav)
    rows: List[dict] = []
    for ch in case.chunks:
        span = tl.chunk_span(ch.chunk_index)
        if span is None:
            continue
        a = int(span[0] * sr)
        b = int(min(span[1], len(x) / sr) * sr)
        lang = resolve_chunk_language(ch, case=case, default_lang=default_lang)
        segs = asr.transcribe(x[a:b], sr, language=lang)
        for seg in segs:
            if seg["start"] is not None:
                seg["start"] = round(seg["start"] + span[0], 4)
            if seg["end"] is not None:
                seg["end"] = round(seg["end"] + span[0], 4)
        hyp_raw = " ".join(s["text"] for s in segs).strip()
        ref_raw = " ".join(str(d.get("text", "")).strip() for d in ch.dialogue_lines if d.get("text")).strip()
        rows.append(
            {
                "case_id": case.case_id,
                "chunk_id": ch.chunk_id,
                "chunk_index": ch.chunk_index,
                "has_dialogue": int(bool(ref_raw)),
                "n_dialogue_lines": len(ch.dialogue_lines),
                "lang": lang,
                "ref": ref_raw,
                "hyp": hyp_raw,
                "segments": segs,
            }
        )
    dl_rows = [r for r in rows if r["has_dialogue"]]
    case_row = {
        "case_id": case.case_id,
        "audio": True,
        "n_chunks_eval": len(rows),
        "n_dialogue_chunks": len(dl_rows),
        "lang": dl_rows[0]["lang"] if dl_rows else default_lang,
        "whisper_model": asr.model_ref,
    }
    return rows, case_row


def evaluate_spr_case(
    case: Case,
    asr_rows: List[dict],
    *,
    default_lang: str = "en",
) -> Tuple[List[dict], dict]:
    """Compute token-level Speech Recall (SPR) from chunk ASR rows."""
    if not asr_rows:
        return [], {
            "case_id": case.case_id,
            "audio": False,
            "n_dialogue_chunks": 0,
            "spr": None,
            "recall_pooled": None,
            "recall_mean": None,
        }

    by_chunk = {ch.chunk_index: ch for ch in case.chunks}
    rows: List[dict] = []
    for r in asr_rows:
        if not r.get("has_dialogue"):
            continue
        ch = by_chunk.get(int(r["chunk_index"]))
        if ch is not None:
            ref = " ".join(str(d.get("text", "")).strip() for d in ch.dialogue_lines if d.get("text")).strip()
            lang = r.get("lang") or resolve_chunk_language(ch, case=case, default_lang=default_lang)
        else:
            ref = str(r.get("ref") or "")
            lang = str(r.get("lang") or default_lang)
        hits, n_ref = recall_tokens(ref, str(r.get("hyp") or ""), lang=lang)
        rows.append(
            {
                "case_id": case.case_id,
                "chunk_id": r["chunk_id"],
                "chunk_index": r["chunk_index"],
                "lang": lang,
                "n_ref_tokens": n_ref,
                "hits": hits,
                "recall": fnum(hits / n_ref) if n_ref > 0 else None,
            }
        )

    valid = [x for x in rows if x["recall"] is not None]
    total_ref = sum(x["n_ref_tokens"] for x in valid)
    pooled = fnum(sum(x["hits"] for x in valid) / total_ref) if total_ref > 0 else None
    mean_val = fnum(np.mean([x["recall"] for x in valid])) if valid else None
    case_row = {
        "case_id": case.case_id,
        "audio": True,
        "n_dialogue_chunks": len(valid),
        "n_ref_tokens_total": total_ref,
        "spr": pooled,
        "recall_pooled": pooled,
        "recall_mean": mean_val,
        "lang": valid[0]["lang"] if valid else default_lang,
    }
    return rows, case_row

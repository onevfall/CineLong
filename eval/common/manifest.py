"""Benchmark manifest loader and visual/audio caption extraction.

Uniformly loads both ``cinelong_bench_30`` (30 cases x 10 chunks) and
``cinelong_longer_15`` (15 cases: 5x30 + 10x20 chunks) manifests and target files.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .io import read_jsonl
from .paths import benchmark_dir

_SUBJ_RE = re.compile(r"<Subject\s+(\d+)>")
_NA = {"", "n/a", "na", "none", "null"}
_LEAD_RE = re.compile(
    r"^\s*(?:At\s+\d+:\d+(?:\.\d+)?\s*,\s*(?:the\s+(?:scene|camera|video)\s+cuts?\s+to\s+)?"
    r"|The\s+video\s+(?:begins|opens|starts)\s+with\s+)",
    re.I,
)
_DLG_RE = re.compile(r"[,:;]?\s*<d>.*?</d>\s*[,.;:!?]?", re.S)
_SPK_TAG_RE = re.compile(r"\s*\(S\d+\)")
_HEAD_SPLIT = re.compile(r"[,;.:(]|\s(?:with|who|wearing|dressed|in\s+(?:his|her|their|a|an|the))\s", re.I)

_MUSIC = (
    r"(?:music|melody|melodies|soundtrack|song|tune|theme|instrumental|piano|guitar|violin|cello|strings|"
    r"orchestra|score|chorus|singing|humming)"
)
_PLAY = (
    r"(?:plays?|playing|played|continues?|continuing|begins?|starts?|swells?|fades?|rises?|builds?|stops?|ends?|"
    r"resumes?|returns?|accompan\w+|intensif\w+|lingers?|grows?|softens?|shifts?|changes?|sets?\s+in|kicks?\s+in|"
    r"comes?\s+in|is\s+playing|can\s+be\s+heard)"
)
_MUSIC_LOOSE = r"(?:music|melody|melodies|soundtrack|song|tune|singing|humming)"
_SOUND_CLAUSE = [
    re.compile(
        rf"^(?:and\s+|as\s+|while\s+)?(?:[\w'-]+,?\s+){{0,6}}{_MUSIC}s?"
        rf"(?:\s+and\s+(?:[\w'-]+\s+){{0,2}}(?:sounds?|noises?|{_MUSIC}s?))?\s+(?:\w+ly\s+)?{_PLAY}\b",
        re.I,
    ),
    re.compile(rf"^(?:and\s+)?(?:[\w'-]+,?\s+){{0,6}}{_MUSIC_LOOSE}s?\b[^,.;!?]{{0,40}}?\b{_PLAY}\b", re.I),
    re.compile(
        r"\b(?:can|could)\s+(?:still\s+|also\s+|faintly\s+|clearly\s+)?be\s+heard\b"
        r"|\b(?:is|are|was|were|becomes?|remains?)\s+(?:\w+ly\s+)?(?:heard|audible)\b",
        re.I,
    ),
    re.compile(r"^(?:and\s+|followed\s+by\s+)?(?:the\s+)?sounds?\s+of\b", re.I),
    re.compile(
        r"^(?:a|an|the)?\s*(?:[\w'-]+,?\s+){0,3}sound(?:\s+effects?\b|\s+(?:accompan\w+|plays?|echo\w*|fills?)\b)",
        re.I,
    ),
]
_SOUND_TAIL = [
    re.compile(
        rf",?\s+(?:as|while|where)\s+(?:the\s+|a\s+|an\s+)?(?:[\w'-]+,?\s+){{0,4}}{_MUSIC}s?"
        rf"\s+(?:\w+ly\s+|still\s+)?{_PLAY}\b[^,.;!?]*",
        re.I,
    ),
    re.compile(
        rf",?\s+(?:accompanied\s+by|amid|over)\s+(?:the\s+|a\s+|an\s+)?(?:[\w'-]+,?\s+){{0,4}}"
        rf"{_MUSIC_LOOSE}s?\b[^,.;!?]*",
        re.I,
    ),
    re.compile(r",?\s+with\s+(?:the\s+|a\s+|an\s+)?(?:[\w'-]+,?\s+){0,3}background\s+music\b[^,.;!?]*", re.I),
    re.compile(
        r",?\s+(?:with|amid|over|accompanied\s+by)\s+(?:the\s+|a\s+|an\s+)?(?:[\w'-]+,?\s+){0,3}"
        r"sounds?\s+of\b[^.;!?]*",
        re.I,
    ),
    re.compile(
        rf",?\s+(?:with|amid|over|accompanied\s+by)\s+(?:the\s+|a\s+|an\s+)?(?:[\w'-]+,?\s+){{0,4}}{_MUSIC}s?"
        r"(?:\s+(?:still\s+)?(?:playing|continuing|in\s+the\s+background))+[^,.;!?]*",
        re.I,
    ),
    re.compile(r",?\s+(?:with|accompanied\s+by)\s+(?:a|an|the)\s+(?:[\w'-]+\s+){0,3}sound(?:\s+effect)?s?\b[^,.;!?]*", re.I),
]
_CLAUSE_SPLIT = re.compile(
    r",\s+(?=[A-Z])|;\s+|,\s+and\s+(?=(?:the\s+|a\s+|an\s+)?(?:[\w'-]+\s+){0,3}(?:sounds?|music|melody|noise)\b)"
)


@dataclass
class Shot:
    index: int
    start_sec: float
    end_sec: float
    text: str
    dialogue: List[dict]
    subjects: List[int] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    chunk_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    continuity: str
    subjects: Dict[str, str]
    scene_setting: str
    dialogue_lines: List[dict]
    shots: List[Shot]
    n_shots_annotated: int
    overall_soundscape: str = ""
    non_diegetic_music: str = ""

    @property
    def n_shots(self) -> int:
        return len(self.shots)

    def internal_cut_offsets(self) -> List[float]:
        return [s.start_sec for s in self.shots[1:]]

    def has_dialogue(self) -> bool:
        return len(self.dialogue_lines) > 0


@dataclass
class Case:
    case_id: str
    total_sec: float
    n_ids: int
    locations: List[str]
    chunks: List[Chunk]
    quota_lang: str = "en"
    n_transitions: int = 0

    def boundaries(self):
        for ch in self.chunks[1:]:
            yield ch.chunk_index, ch.continuity, ch.start_sec


def _parse_shot(s: dict) -> Shot:
    text = s.get("text", "") or ""
    return Shot(
        index=int(s["index"]),
        start_sec=float(s["start_sec"]),
        end_sec=float(s.get("end_sec", 0.0)),
        text=text,
        dialogue=list(s.get("dialogue") or []),
        subjects=sorted({int(x) for x in _SUBJ_RE.findall(text)}),
    )


def _parse_chunk(c: dict) -> Chunk:
    shots = [_parse_shot(s) for s in (c.get("shots") or [])]
    return Chunk(
        chunk_id=str(c["chunk_id"]),
        chunk_index=int(c["chunk_index"]),
        start_sec=float(c.get("start_sec_24", c.get("start_sec", 0.0))),
        end_sec=float(c.get("end_sec_24", c.get("end_sec", 0.0))),
        duration_sec=float(c.get("duration_sec", 14.375)),
        continuity=str(c.get("continuity", "first" if int(c["chunk_index"]) == 0 else "cut")),
        subjects=dict(c.get("subjects") or {}),
        scene_setting=str(c.get("scene_setting") or ""),
        dialogue_lines=list(c.get("dialogue_lines") or []),
        shots=shots,
        n_shots_annotated=int(c.get("n_shots_annotated", len(shots))),
        overall_soundscape=str(c.get("overall_soundscape") or ""),
        non_diegetic_music=str(c.get("non_diegetic_music") or ""),
    )


def load_manifest(
    benchmark: str = "bench30",
    benchmark_root: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
) -> Dict[str, Case]:
    """Load cases from a benchmark's ``eval_manifest.json``."""
    if manifest_path is not None:
        path = Path(manifest_path)
    else:
        path = benchmark_dir(benchmark, override=benchmark_root) / "eval_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark eval_manifest.json not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases: Dict[str, Case] = {}
    for c in data["cases"]:
        locs_raw = c.get("locations") or ""
        if isinstance(locs_raw, list):
            locs = [str(x).strip() for x in locs_raw if str(x).strip()]
        else:
            locs = [x.strip() for x in str(locs_raw).split("|") if x.strip()]
        cases[c["case_id"]] = Case(
            case_id=str(c["case_id"]),
            total_sec=float(c.get("total_sec", 0.0)),
            n_ids=int(c.get("n_ids_merged", 0) or 0),
            locations=locs,
            chunks=[_parse_chunk(ch) for ch in c["chunks"]],
            quota_lang=str(c.get("quota_lang") or "en"),
            n_transitions=int(c.get("n_transitions", 0) or 0),
        )
    return cases


def select_cases(cases: Dict[str, Case], case_ids: Optional[Sequence[str]] = None) -> List[Case]:
    if not case_ids:
        return [cases[k] for k in sorted(cases)]
    missing = [cid for cid in case_ids if cid not in cases]
    if missing:
        raise KeyError(f"Requested case_id(s) not in benchmark manifest: {missing}")
    return [cases[cid] for cid in case_ids]


def load_recall_targets(
    task: str,
    benchmark: str = "bench30",
    benchmark_root: Optional[str | Path] = None,
) -> List[dict]:
    """Load BGR (``bgr``) or SBR (``sbr``) target JSONL for ``bench30`` or ``longer15``."""
    bdir = benchmark_dir(benchmark, override=benchmark_root) / "targets"
    if task == "bgr":
        candidates = ["bgr_30.jsonl", "bgr.jsonl", "scene_return_targets.jsonl"]
    elif task == "sbr":
        candidates = ["sbr_52.jsonl", "sbr.jsonl", "subject_mem_pairs.jsonl"]
    else:
        raise ValueError(f"Unknown recall task {task!r}; expected 'bgr' or 'sbr'")
    for name in candidates:
        p = bdir / name
        if p.is_file():
            return read_jsonl(p)
    raise FileNotFoundError(f"No {task} target file found in {bdir} (tried {candidates})")


def subject_noun(desc: str) -> str:
    head = _HEAD_SPLIT.split(desc.strip(), maxsplit=1)[0]
    head = re.sub(r"^(?:a|an|the)\s+", "", head.strip(), flags=re.I)
    return " ".join(head.split()[:6]) or "person"


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def drop_sound(text: str) -> str:
    for pat in _SOUND_TAIL:
        text = pat.sub("", text)
    out: List[str] = []
    for sent in _split_sentences(text):
        body, end = (sent[:-1], sent[-1]) if sent[-1] in ".!?" else (sent, ".")
        kept = [c for c in _CLAUSE_SPLIT.split(body) if c.strip() and not any(p.search(c.strip()) for p in _SOUND_CLAUSE)]
        if kept:
            out.append(", ".join(k.strip() for k in kept) + end)
    return " ".join(out)


def shot_caption(sh: Shot, ch: Chunk, keep_sound: bool = False) -> str:
    """Convert a scripted shot description into a clean visual caption for CLIP evaluation."""
    text = _DLG_RE.sub(". ", sh.text or "")
    text = _LEAD_RE.sub("", text, count=1)
    text = _SPK_TAG_RE.sub("", text)
    seen = set()

    def _sub(match):
        k = match.group(1)
        noun = subject_noun(ch.subjects.get(k, "") or "person")
        if k in seen:
            return f"the {noun}"
        seen.add(k)
        return f"{'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"

    text = _SUBJ_RE.sub(_sub, text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"[,;:]\s*(?=[.!?])", "", text)
    text = re.sub(r"([.!?])(?:\s*[.!?])+", r"\1", text)
    text = re.sub(r"^\s*[.!?,;:]\s*", "", " ".join(text.split()))
    return text if keep_sound else drop_sound(text)


def sentences(text: str) -> List[str]:
    return [s for s in _split_sentences(text) if len(s.split()) >= 3]


def audio_caption(ch: Chunk) -> str:
    parts = [p.strip() for p in (ch.overall_soundscape, ch.non_diegetic_music) if p and p.strip().lower() not in _NA]
    return " ".join(parts)

"""JSON/JSONL I/O, hashing, and numeric formatting helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, List, Optional


def read_jsonl(path: Path) -> List[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    buf = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp.write_text(buf, encoding="utf-8")
    os.replace(tmp, path)


def atomic_json(path: Path, value: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def fnum(value: Any, nd: int = 4) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, nd)
    except (TypeError, ValueError):
        return None


def stable_hash(*parts: Any, n: int = 16) -> str:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, (dict, list, tuple)):
            raw = json.dumps(part, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        else:
            raw = str(part)
        h.update(raw.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:n]


def file_sha256(path: str | Path, *, n: int = 64) -> str:
    """Compute a streaming SHA-256 digest of a file's contents."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]

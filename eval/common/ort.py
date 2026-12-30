"""ONNX Runtime helpers with bounded CPU thread pools and safe provider selection."""

from __future__ import annotations

import os
from typing import List

_PATCHED = False


def ort_threads() -> int:
    raw = os.environ.get("CINELONG_ORT_THREADS") or os.environ.get("OMP_NUM_THREADS") or "4"
    try:
        return max(1, int(raw))
    except ValueError:
        return 4


def session_options(threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads if threads is not None else ort_threads()
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return so


def limit_threads(threads: int | None = None) -> None:
    """Cap default ONNX Runtime session threads so nested libraries (e.g. InsightFace) stay bounded."""
    global _PATCHED
    if _PATCHED:
        return
    import onnxruntime as ort

    orig_init = ort.InferenceSession.__init__

    def _patched_init(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
        if sess_options is None:
            sess_options = session_options(threads)
        return orig_init(
            self,
            path_or_bytes,
            sess_options=sess_options,
            providers=providers,
            provider_options=provider_options,
            **kw,
        )

    ort.InferenceSession.__init__ = _patched_init
    _PATCHED = True


def providers(device: str = "cpu") -> List[str]:
    """Return safe ONNX Runtime execution providers (CPU by default unless CINELONG_ORT_CUDA=1)."""
    import onnxruntime as ort

    limit_threads()
    if not device.startswith("cuda") or os.environ.get("CINELONG_ORT_CUDA", "0") != "1":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

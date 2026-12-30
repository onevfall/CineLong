"""Track 1.5 — Cross-shot Voice Consistency (VC).

Pipeline:
  1. Optional TIGER-DnR cinematic dialogue stem separation (44.1 kHz -> 16 kHz)
     so background music and sound effects do not color speaker embeddings.
  2. Monotonic DP alignment (Needleman-Wunsch style on normalized text similarity)
     between timestamped Whisper ASR segments and scripted speaker dialogue lines.
  3. 3D-Speaker CAM++ (``campplus.onnx``, 80-mel Kaldi fbank) speaker embeddings
     averaged per ``(speaker, shot_unit)`` and compared across all same-speaker
     shot pairs by cosine similarity.
"""

from __future__ import annotations

import difflib
import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.io import fnum
from ..common.manifest import Case
from ..common.media import extract_audio, load_wav
from ..common.ort import providers as ort_providers
from ..common.paths import AUDIO_SR, resolve_model_path, scratch_dir
from ..common.timeline import ModelTimeline
from .asr_and_spr import normalize_text
from .shot_cut import shot_units

SEP_SR = 44100
DIALOG_TRACK = 2
MIN_SEG_SEC = 0.6
ALIGN_THR = 0.3


class DialogueStems:
    """Separates and caches the 16 kHz dialogue stem via TIGER-DnR."""

    def __init__(self, device: str = "cuda", models_dir: Optional[str | Path] = None):
        self.device = device
        self.models_dir = models_dir
        self.model = None

    def _load(self) -> None:
        from .third_party.tiger_dnr import load_tiger_dnr

        model_dir = Path(resolve_model_path("tiger_dnr", models_dir=self.models_dir))
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Missing TIGER-DnR weights at {model_dir}. Set CINELONG_EVAL_MODELS_DIR or CINELONG_MODEL_TIGER_DNR."
            )
        m = load_tiger_dnr(model_dir)
        del m.effect, m.music
        self.model = m.to(self.device)

    def separate(self, x: np.ndarray):
        import torch

        if self.model is None:
            self._load()
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)[None, None]
        with torch.no_grad():
            return self.model.wav_chunk_inference(self.model.dialog, t)[DIALOG_TRACK][0].float().cpu()

    def __call__(self, video: Path) -> Optional[Path]:
        video = Path(video)
        st = video.stat()
        h = hashlib.sha256(f"{video.resolve()}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:12]
        out_dir = scratch_dir() / f"dlg{AUDIO_SR}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{video.stem}_{h}.wav"
        if out.exists() and out.stat().st_size > 1000:
            return out
        mix = extract_audio(video, sr=SEP_SR)
        if mix is None:
            return None
        import soundfile as sf
        import torchaudio

        x, sr = load_wav(mix)
        y = torchaudio.functional.resample(self.separate(x), sr, AUDIO_SR).numpy()
        tmp = out.with_name(f"{out.stem}.tmp.wav")
        sf.write(str(tmp), y, AUDIO_SR, subtype="FLOAT")
        tmp.replace(out)
        return out

    def free(self) -> None:
        if self.model is not None:
            import torch

            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def align_segments(
    segs: Sequence[dict],
    lines: Sequence[dict],
    align_thr: float = ALIGN_THR,
) -> List[Optional[int]]:
    """Monotonic Needleman-Wunsch DP alignment from ASR segments to scripted dialogue lines."""
    if not segs or not lines:
        return [None] * len(segs)

    s_norm = [normalize_text(str(s.get("text", ""))) for s in segs]
    l_norm = [normalize_text(str(l.get("text", ""))) for l in lines]
    n, m = len(s_norm), len(l_norm)
    sim = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            if s_norm[i] and l_norm[j]:
                sim[i, j] = difflib.SequenceMatcher(None, s_norm[i], l_norm[j]).ratio()

    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cands = (dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + sim[i - 1, j - 1])
            k = int(np.argmax(cands))
            dp[i, j] = cands[k]
            bt[i, j] = k

    out: List[Optional[int]] = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        k = int(bt[i, j])
        if k == 2:
            if sim[i - 1, j - 1] >= align_thr:
                sp = lines[j - 1].get("speaker")
                out[i - 1] = int(sp) if sp is not None else None
            i -= 1
            j -= 1
        elif k == 0:
            i -= 1
        else:
            j -= 1
    return out


class CamPlusPlus:
    """3D-Speaker CAM++ ONNX speaker embedding extractor (192-d, 80-mel Kaldi fbank)."""

    def __init__(self, device: str = "cuda", models_dir: Optional[str | Path] = None):
        import onnxruntime as ort
        import torch

        ckpt = Path(resolve_model_path("campplus", models_dir=models_dir))
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Missing CAM++ ONNX model at {ckpt}. Set CINELONG_EVAL_MODELS_DIR or CINELONG_MODEL_CAMPPLUS."
            )
        self.torch = torch
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(ckpt), sess_options=so, providers=ort_providers(device))
        self.inp_name = self.sess.get_inputs()[0].name

    def __call__(self, x: np.ndarray, sr: int = AUDIO_SR) -> np.ndarray:
        import torchaudio

        wav = self.torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
        feat = torchaudio.compliance.kaldi.fbank(wav, num_mel_bins=80, dither=0, sample_frequency=sr)
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = self.sess.run(None, {self.inp_name: feat.unsqueeze(0).numpy().astype(np.float32)})[0][0]
        return emb / (np.linalg.norm(emb) + 1e-8)


def evaluate_voice_case(
    case: Case,
    tl: ModelTimeline,
    asr_rows: List[dict],
    emb: CamPlusPlus,
    det_cuts: Sequence[float],
    audio_fn: Callable[[Path], Optional[Path]] = extract_audio,
) -> Tuple[List[dict], dict]:
    """Compute cross-shot same-speaker CAM++ cosine similarity for ``case``."""
    wav = audio_fn(tl.video)
    if wav is None:
        return [], {"case_id": case.case_id, "audio": False, "vc": None, "voice": None, "n_pairs": 0}
    x, sr = load_wav(wav)
    units, info = shot_units(case, tl, det_cuts)
    by_chunk = {int(r["chunk_index"]): r for r in asr_rows}

    spk_unit: Dict[Tuple[int, str], List[np.ndarray]] = {}
    n_aligned = 0
    for ch in case.chunks:
        r = by_chunk.get(ch.chunk_index)
        if not r or not ch.dialogue_lines:
            continue
        cu = [u for u in units if u["chunk_index"] == ch.chunk_index]
        segs = [s for s in r.get("segments", []) if s.get("start") is not None and s.get("end") is not None]
        for s, sp in zip(segs, align_segments(segs, ch.dialogue_lines)):
            if sp is None or not cu:
                continue
            u = max(cu, key=lambda v: min(s["end"], v["t1"]) - max(s["start"], v["t0"]))
            a = int(max(s["start"], u["t0"]) * sr)
            b = int(min(s["end"], u["t1"], len(x) / sr) * sr)
            if b - a < int(MIN_SEG_SEC * sr):
                continue
            spk_unit.setdefault((sp, u["unit"]), []).append(emb(x[a:b], sr))
            n_aligned += 1

    centroids: Dict[Tuple[int, str], np.ndarray] = {}
    for key, es in spk_unit.items():
        c = np.mean(es, axis=0)
        centroids[key] = c / (np.linalg.norm(c) + 1e-8)

    by_unit = {u["unit"]: u for u in units}
    pair_rows: List[dict] = []
    vals: List[float] = []
    for sp in sorted({k[0] for k in centroids}):
        us = sorted((u for s, u in centroids if s == sp), key=lambda u: by_unit[u]["order"])
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                ua, ub = by_unit[us[i]], by_unit[us[j]]
                cos = float(centroids[(sp, us[i])] @ centroids[(sp, us[j])])
                vals.append(cos)
                pair_rows.append(
                    {
                        "case_id": case.case_id,
                        "unit_a": ua["unit"],
                        "unit_b": ub["unit"],
                        "chunk_a": ua["chunk_index"],
                        "chunk_b": ub["chunk_index"],
                        "same_chunk": int(ua["chunk_index"] == ub["chunk_index"]),
                        "gap": ub["order"] - ua["order"],
                        "speaker": sp,
                        "cos": fnum(cos),
                        "n_seg_a": len(spk_unit[(sp, us[i])]),
                        "n_seg_b": len(spk_unit[(sp, us[j])]),
                    }
                )

    mean_vc = fnum(float(np.mean(vals))) if vals else None
    case_row = {
        "case_id": case.case_id,
        "audio": True,
        "vc": mean_vc,
        "voice": mean_vc,
        "n_pairs": len(vals),
        "n_segments_aligned": n_aligned,
        "n_speakers": len({k[0] for k in centroids}),
        "n_shots_with_speech": len({k[1] for k in centroids}),
        "n_shots": len(units),
        "n_shots_dropped": info["n_dropped"],
        "n_chunks_unsplit": len(info["unsplit_chunks"]),
    }
    return pair_rows, case_row

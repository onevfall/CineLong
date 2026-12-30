"""Track 2.1 — Audio Continuity (AC) & Appendix D.3 boundary metrics.

Computed on the stitched ``rollout.mp4`` at exact seam timestamps derived from
``eval/common/timeline.py`` (actual per-slot ``output_frames``):
  - ``clap_ac`` (Audio Continuity): cosine similarity between 2.0 s pre-seam
    and 2.0 s post-seam CLAP audio embeddings (higher = smoother).
  - ``loudness_jump_db`` (LJ): ``|RMS_dB(0.5s after) - RMS_dB(0.5s before)|``.
  - ``gap_sec`` (SG): contiguous 20 ms frames straddling the seam that sit
    ``>= 20 dB`` below the 4.0 s context median level.
  - ``spectral_jump_db``: mean absolute difference across 64 log-mel bands between
    the 0.5 s windows before and after the seam.
  - ``transient_ratio_db``: 10 ms high-passed burst energy at the seam relative
    to the median 10 ms window of the 4.0 s context.
  - ``cutoff_word_rate`` / ``bw_fragment_rate`` / ``bw_low_prob_rate``: boundary
    speech truncation / low-confidence word rate from word-timestamped Whisper ASR.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.io import fnum
from ..common.manifest import Case
from ..common.media import decode_audio_pcm, probe
from ..common.paths import resolve_model_path
from ..common.timeline import ModelTimeline

RATE = 32_000
CLAP_SR = 48_000
CONTEXT_SEC = 2.0
EDGE_SEC = 0.5
FRAME_SEC = 0.02
N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 64

# Boundary speech / cut-off word constants (Appendix D.3)
PRE_SPEECH_WIN = 0.5
BOUNDARY_TOUCH_SEC = 0.2
LOW_PROB_THR = 0.5
FRAGMENT_ENDINGS = ("-", "\u2014", "\u2013", "...", "\u2026")


def _hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freq = np.asarray(freq, dtype=np.float64)
    mel = freq / f_sp
    mask = freq >= min_log_hz
    mel[mask] = min_log_mel + np.log(freq[mask] / min_log_hz) / logstep
    return mel


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mel = np.asarray(mel, dtype=np.float64)
    hz = f_sp * mel
    mask = mel >= min_log_mel
    hz[mask] = min_log_hz * np.exp(logstep * (mel[mask] - min_log_mel))
    return hz


def mel_filterbank(sr: int = RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Slaney-normalized triangular Mel filterbank matching ``librosa.filters.mel``."""
    fmax = sr / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, fmax, n_freqs, dtype=np.float64)
    mel_min = float(_hz_to_mel_slaney(np.array([0.0]))[0])
    mel_max = float(_hz_to_mel_slaney(np.array([fmax]))[0])
    mels = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz_slaney(mels)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights


def _stft_power(x: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pad = n_fft // 2
    if len(x) == 0:
        return np.zeros((n_fft // 2 + 1, 1), dtype=np.float64)
    mode = "reflect" if len(x) > pad else "constant"
    padded = np.pad(x, (pad, pad), mode=mode)
    n_frames = 1 + max(0, (len(padded) - n_fft) // hop_length)
    # Periodic Hann window matching scipy/librosa default (fftbins=True).
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, n_fft),
        strides=(padded.strides[0] * hop_length, padded.strides[0]),
    )
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    return (spec.real**2 + spec.imag**2).T


def _rms_db(x: np.ndarray) -> float:
    return 10.0 * math.log10(float(np.mean(np.square(x, dtype=np.float64))) + 1e-10)


def _frame_db(x: np.ndarray, sr: int = RATE) -> np.ndarray:
    n = int(round(FRAME_SEC * sr))
    count = len(x) // n
    if count == 0:
        return np.array([_rms_db(x)], dtype=np.float64)
    frames = x[: count * n].reshape(count, n).astype(np.float64)
    return 10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-10)


def _mel_db(x: np.ndarray, mel: np.ndarray) -> np.ndarray:
    power = _stft_power(x, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return 10.0 * np.log10(mel @ power + 1e-10).mean(axis=1)


def compute_boundary_features(
    left: np.ndarray,
    right: np.ndarray,
    *,
    sr: int = RATE,
    mel: Optional[np.ndarray] = None,
) -> dict:
    """Compute LJ, SG, Spectral Jump, and Transient Ratio across a seam.

    ``left`` is the 2.0 s audio immediately before the seam and ``right`` is the
    2.0 s audio immediately after the seam.
    """
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    edge = int(round(EDGE_SEC * sr))
    if len(left) < edge or len(right) < edge:
        raise ValueError(f"Expected >= {edge} samples on each side, got left={len(left)}, right={len(right)}")
    if mel is None:
        mel = mel_filterbank(sr=sr, n_fft=N_FFT, n_mels=N_MELS)

    a, b = left[-edge:], right[:edge]

    # Loudness jump (0.5 s RMS dB step)
    loudness_jump_db = abs(_rms_db(b) - _rms_db(a))

    # Spectral jump (mean absolute diff across 64 log-mel bands over 0.5 s windows)
    spectral_jump_db = float(np.mean(np.abs(_mel_db(b, mel) - _mel_db(a, mel))))

    # Transient ratio (10 ms high-passed burst at seam vs median 10 ms context window)
    joined = np.concatenate([left, right])
    hp = np.diff(joined.astype(np.float64))
    w = max(1, int(round(0.01 * sr)))
    centre = len(left)
    burst = float(np.mean(hp[max(0, centre - w // 2) : centre + w // 2] ** 2))
    n_win = len(hp) // w
    if n_win > 0:
        windows = hp[: n_win * w].reshape(n_win, w)
        typical = float(np.median(np.mean(windows**2, axis=1)))
    else:
        typical = burst
    transient_ratio_db = max(0.0, 10.0 * math.log10((burst + 1e-12) / (typical + 1e-12)))

    # Silence gap: contiguous 20 ms frames straddling the seam >= 20 dB below 4 s context median
    levels_l = _frame_db(left, sr=sr)
    levels_r = _frame_db(right, sr=sr)
    floor_db = float(np.median(np.concatenate([levels_l, levels_r]))) - 20.0
    gap_frames = 0
    for val in levels_l[::-1]:
        if val >= floor_db:
            break
        gap_frames += 1
    for val in levels_r:
        if val >= floor_db:
            break
        gap_frames += 1
    gap_sec = gap_frames * FRAME_SEC

    return {
        "loudness_jump_db": float(loudness_jump_db),
        "spectral_jump_db": float(spectral_jump_db),
        "transient_ratio_db": float(transient_ratio_db),
        "gap_sec": float(gap_sec),
    }


def measure_seam_speech(
    words: Sequence[dict],
    seam_sec: float,
    *,
    pre_win: float = PRE_SPEECH_WIN,
    touch_sec: float = BOUNDARY_TOUCH_SEC,
    low_prob_thr: float = LOW_PROB_THR,
    probs_available: Optional[bool] = None,
) -> dict:
    """Measure boundary speech truncation (cut-off words) around ``seam_sec``.

    Each item in ``words`` has keys ``start`` (or ``s``), ``end`` (or ``e``),
    ``word`` (or ``w``), and optional ``probability`` (or ``p``). When word-level
    probabilities are unavailable (e.g., Transformers fallback without
    ``faster-whisper``), ``bw_low_prob`` and the combined ``cutoff_word`` metric
    are reported as ``None`` rather than silently collapsing to fragments alone.
    """
    norm_words = []
    for w in words:
        s = float(w.get("start", w.get("s", 0.0)))
        e = float(w.get("end", w.get("e", s)))
        txt = str(w.get("word", w.get("w", ""))).strip()
        prob = w.get("probability", w.get("p"))
        norm_words.append({"s": s, "e": e, "w": txt, "p": float(prob) if prob is not None else None})

    p = float(seam_sec)
    speech_active = int(any((w["s"] < p < w["e"]) or (p - pre_win <= w["e"] <= p) for w in norm_words))
    bw = [w for w in norm_words if (w["s"] < p < w["e"]) or (p - touch_sec <= w["e"] <= p)]
    probs = [w["p"] for w in bw if w["p"] is not None]
    if probs_available is None:
        has_probs = (not norm_words) or any(w["p"] is not None for w in norm_words)
    else:
        has_probs = bool(probs_available)

    bw_min_prob = min(probs) if probs else None
    bw_fragment = int(any(w["w"].endswith(FRAGMENT_ENDINGS) for w in bw))
    if not has_probs or (bw and not probs):
        bw_low_prob: Optional[int] = None
        cutoff_word: Optional[int] = None
    else:
        bw_low_prob = int(bw_min_prob is not None and bw_min_prob < low_prob_thr)
        cutoff_word = int(bool(bw_fragment or bw_low_prob))

    return {
        "speech_active": speech_active,
        "bw_n": len(bw),
        "bw_min_prob": round(bw_min_prob, 4) if bw_min_prob is not None else None,
        "bw_fragment": bw_fragment,
        "bw_low_prob": bw_low_prob,
        "cutoff_word": cutoff_word,
        "word_probs_available": has_probs,
        "bw_text": " ".join(w["w"] for w in bw),
    }


class ClapContinuityScorer:
    """LAION-CLAP audio embedder for 2.0 s pre/post seam Audio Continuity (AC)."""

    def __init__(
        self,
        device: str = "cuda",
        models_dir: Optional[str | Path] = None,
        allow_hf_fallback: bool = True,
    ):
        import torch
        from transformers import ClapModel, ClapProcessor

        model_ref = str(resolve_model_path("laion_clap", models_dir=models_dir, allow_hf_fallback=allow_hf_fallback))
        self.torch = torch
        self.device = device
        self.model = ClapModel.from_pretrained(model_ref).float().to(device).eval()
        self.proc = ClapProcessor.from_pretrained(model_ref)

    def embed_batch(self, clips_32k: Sequence[np.ndarray], src_sr: int = RATE) -> np.ndarray:
        from scipy.signal import resample_poly

        g = math.gcd(CLAP_SR, src_sr)
        up, down = CLAP_SR // g, src_sr // g
        clips_48k = [resample_poly(np.asarray(c, dtype=np.float32), up, down).astype(np.float32) for c in clips_32k]
        inp = self.proc.feature_extractor(clips_48k, sampling_rate=CLAP_SR, return_tensors="pt", padding=True)
        inp = {k: (v.float() if v.is_floating_point() else v).to(self.device) for k, v in inp.items()}
        with self.torch.no_grad():
            emb = self.model.get_audio_features(**inp)
            emb = emb if isinstance(emb, self.torch.Tensor) else emb.pooler_output
            emb = emb.float()
            emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
        return emb.cpu().numpy()


class WordTimestampASR:
    """Word-timestamped Whisper ASR for Appendix D.3 cut-off word measurement."""

    def __init__(
        self,
        device: str = "cuda",
        whisper_model: str = "whisper-large-v3",
        models_dir: Optional[str | Path] = None,
        language: str = "en",
    ):
        self.language = language
        self.backend = "transformers"
        self.supports_word_probs = False
        model_ref = str(
            resolve_model_path(
                "whisper_large_v3" if "turbo" not in whisper_model else "whisper_large_v3_turbo",
                models_dir=models_dir,
                allow_hf_fallback=True,
            )
        )
        try:
            from faster_whisper import WhisperModel

            self._fw = WhisperModel(
                model_ref,
                device="cuda" if device.startswith("cuda") else "cpu",
                compute_type="float16" if device.startswith("cuda") else "int8",
            )
            self.backend = "faster_whisper"
            self.supports_word_probs = True
        except Exception:
            import torch
            from transformers import pipeline

            print(
                "[track2/boundary_audio] WARNING: faster-whisper unavailable; falling back to "
                "transformers word timestamps without word probabilities (bw_low_prob_rate and "
                "combined cutoff_word_rate will be reported as None; install faster-whisper for full metrics).",
                flush=True,
            )
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=model_ref,
                torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
                device=0 if device.startswith("cuda") else -1,
                chunk_length_s=30,
                batch_size=8,
            )

    def transcribe_words(self, audio_16k: np.ndarray, sr: int = 16000) -> List[dict]:
        if self.backend == "faster_whisper":
            segments, _ = self._fw.transcribe(
                audio_16k.astype(np.float32),
                language=self.language,
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            words: List[dict] = []
            for seg in segments:
                for w in seg.words or []:
                    words.append(
                        {
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "word": str(w.word).strip(),
                            "probability": round(float(w.probability), 4),
                        }
                    )
            return words

        out = self._pipe(
            {"raw": audio_16k.astype(np.float32), "sampling_rate": sr},
            return_timestamps="word",
            generate_kwargs={"language": self.language, "task": "transcribe"},
        )
        words = []
        for ch in out.get("chunks", []):
            s, e = ch.get("timestamp") or (None, None)
            if s is None or e is None:
                continue
            words.append({"start": round(float(s), 3), "end": round(float(e), 3), "word": str(ch.get("text", "")).strip(), "probability": None})
        return words


def evaluate_boundary_audio_case(
    case: Case,
    tl: ModelTimeline,
    *,
    clap: Optional[ClapContinuityScorer] = None,
    word_asr: Optional[WordTimestampASR] = None,
    mel: Optional[np.ndarray] = None,
) -> Tuple[List[dict], dict]:
    """Compute seam-level CLAP AC, LJ, SG, Spectral Jump, Transient Ratio, and optional Cut-off Words."""
    if not probe(tl.video).get("has_audio"):
        return [], {"case_id": case.case_id, "audio": False, "n_seams": 0}

    audio = decode_audio_pcm(tl.video, sr=RATE)
    ctx = int(round(CONTEXT_SEC * RATE))
    mel_fb = mel if mel is not None else mel_filterbank(sr=RATE, n_fft=N_FFT, n_mels=N_MELS)

    words: Optional[List[dict]] = None
    if word_asr is not None:
        from scipy.signal import resample_poly

        audio_16k = resample_poly(audio, 1, 2).astype(np.float32)
        words = word_asr.transcribe_words(audio_16k, sr=16000)

    seams_samples = tl.seam_samples(rate=RATE)
    seams_times = dict(tl.seam_times())

    seam_rows: List[dict] = []
    valid_pairs: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for chunk_idx, cut_sample in seams_samples:
        seam_sec = seams_times.get(chunk_idx, cut_sample / float(RATE))
        left = audio[max(0, cut_sample - ctx) : cut_sample]
        right = audio[cut_sample : cut_sample + ctx]
        row: dict = {
            "case_id": case.case_id,
            "chunk_index": chunk_idx,
            "cut_sample": int(cut_sample),
            "seam_sec": round(float(seam_sec), 4),
        }
        if len(left) < ctx or len(right) < ctx:
            row["status"] = "technical_error"
            row["error"] = f"short context left={len(left)} right={len(right)} at sample {cut_sample} of {len(audio)}"
        else:
            row["status"] = "ok"
            row.update(compute_boundary_features(left, right, sr=RATE, mel=mel_fb))
            valid_pairs.append((len(seam_rows), left, right))
            if words is not None:
                row.update(
                    measure_seam_speech(
                        words,
                        seam_sec,
                        probs_available=getattr(word_asr, "supports_word_probs", True),
                    )
                )
        seam_rows.append(row)

    if clap is not None and valid_pairs:
        for start in range(0, len(valid_pairs), 16):
            batch = valid_pairs[start : start + 16]
            clips = [arr for _, l_arr, r_arr in batch for arr in (l_arr, r_arr)]
            embs = clap.embed_batch(clips, src_sr=RATE)
            for i, (row_idx, _, _) in enumerate(batch):
                ac = float(embs[2 * i] @ embs[2 * i + 1])
                seam_rows[row_idx]["clap_ac"] = round(ac, 5)
                seam_rows[row_idx]["clap_distance"] = round(1.0 - ac, 5)

    ok_rows = [r for r in seam_rows if r.get("status") == "ok"]

    def _mean(key: str) -> Optional[float]:
        vals = [float(r[key]) for r in ok_rows if isinstance(r.get(key), (int, float))]
        return fnum(float(np.mean(vals))) if vals else None

    case_row: dict = {
        "case_id": case.case_id,
        "audio": True,
        "n_seams": len(seam_rows),
        "n_seams_ok": len(ok_rows),
        "clap_ac": _mean("clap_ac"),
        "loudness_jump_db": _mean("loudness_jump_db"),
        "gap_sec": _mean("gap_sec"),
        "spectral_jump_db": _mean("spectral_jump_db"),
        "transient_ratio_db": _mean("transient_ratio_db"),
    }
    if words is not None:
        bw_rows = [r for r in ok_rows if r.get("bw_n", 0) > 0]
        bw_cutoffs = [float(r["cutoff_word"]) for r in bw_rows if isinstance(r.get("cutoff_word"), (int, float))]
        case_row["word_probs_available"] = bool(getattr(word_asr, "supports_word_probs", True))
        case_row["speech_active_rate"] = _mean("speech_active")
        case_row["cutoff_word_rate"] = _mean("cutoff_word")
        case_row["cutoff_word_rate_given_bw"] = fnum(float(np.mean(bw_cutoffs))) if bw_cutoffs else None
        case_row["bw_fragment_rate"] = _mean("bw_fragment")
        case_row["bw_low_prob_rate"] = _mean("bw_low_prob")
    return seam_rows, case_row

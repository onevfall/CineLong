"""FFmpeg / FFprobe / OpenCV media utilities."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .paths import AUDIO_SR, ffmpeg_bin, ffprobe_bin, scratch_dir


def probe(video: Path, ffprobe: Optional[str] = None) -> dict:
    """Inspect video and audio stream metadata via ffprobe."""
    video = Path(video)
    cmd = [
        ffprobe or ffprobe_bin(),
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    res: dict = {
        "has_audio": False,
        "fps": None,
        "width": None,
        "height": None,
        "nb_frames": None,
        "duration": None,
        "sample_rate": None,
    }
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video" and res["fps"] is None:
            rate = stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "0/1"
            num, _, den = rate.partition("/")
            den_f = float(den or 1)
            res["fps"] = float(num) / den_f if den_f else 0.0
            res["width"] = int(stream.get("width") or 0)
            res["height"] = int(stream.get("height") or 0)
            nb = stream.get("nb_frames")
            res["nb_frames"] = int(nb) if nb and str(nb).isdigit() else None
            res["video_duration"] = float(stream.get("duration") or 0.0)
        elif stream.get("codec_type") == "audio":
            res["has_audio"] = True
            res["sample_rate"] = int(stream.get("sample_rate") or 0)
            res["audio_duration"] = float(stream.get("duration") or 0.0)
    res["duration"] = float(info.get("format", {}).get("duration") or res.get("video_duration") or 0.0)
    if res["nb_frames"] is None:
        # Fallback to counting packets when container omits nb_frames metadata.
        cnt_cmd = [
            ffprobe or ffprobe_bin(),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "json",
            str(video),
        ]
        cnt_info = json.loads(subprocess.run(cnt_cmd, capture_output=True, text=True, check=True).stdout)
        streams = cnt_info.get("streams") or []
        if streams and streams[0].get("nb_read_packets"):
            res["nb_frames"] = int(streams[0]["nb_read_packets"])
    return res


def _cache_path(video: Path, tag: str, ext: str, cache_root: Optional[Path] = None) -> Path:
    st = Path(video).stat()
    key = f"{Path(video).resolve()}:{st.st_size}:{int(st.st_mtime)}"
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    d = (cache_root or scratch_dir()) / tag
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{Path(video).stem}_{h}{ext}"


def extract_audio(
    video: Path,
    sr: int = AUDIO_SR,
    cache_root: Optional[Path] = None,
    ffmpeg: Optional[str] = None,
) -> Optional[Path]:
    """Decode audio stream to mono PCM WAV in scratch space. Returns None if silent."""
    video = Path(video)
    if not probe(video).get("has_audio"):
        return None
    wav = _cache_path(video, f"wav{sr}", ".wav", cache_root=cache_root)
    if not wav.exists() or wav.stat().st_size < 1000:
        tmp = wav.with_name(f"{wav.stem}.tmp.wav")
        subprocess.run(
            [
                ffmpeg or ffmpeg_bin(),
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(video),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-acodec",
                "pcm_s16le",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(wav)
    return wav


def decode_audio_pcm(video: Path, sr: int = 32000, ffmpeg: Optional[str] = None) -> np.ndarray:
    """Decode audio stream directly to a float32 mono numpy array via ffmpeg stdout."""
    cmd = [
        ffmpeg or ffmpeg_bin(),
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(video),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.check_output(cmd, timeout=300)
    return np.frombuffer(raw, dtype="<f4").copy()


def load_wav(wav: Path) -> Tuple[np.ndarray, int]:
    """Read a WAV file into float32 mono waveform + sample rate."""
    try:
        import soundfile as sf

        x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return np.asarray(x, dtype=np.float32), int(sr)
    except ImportError:
        import wave

        with wave.open(str(wav), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            x = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if n_ch > 1:
            x = x.reshape(-1, n_ch).mean(axis=1)
        return x, int(sr)


class FrameReader:
    """Random and sequential OpenCV video frame reader (BGR uint8)."""

    def __init__(self, video: Path):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 24.0)
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._pos = -1

    def time_to_frame(self, t: float) -> int:
        return int(round(t * self.fps))

    def read_frame(self, idx: int) -> Optional[np.ndarray]:
        if self.n_frames <= 0:
            return None
        idx = max(0, min(int(idx), self.n_frames - 1))
        if idx != self._pos + 1:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._pos = idx
        return frame

    def read_at_time(self, t: float) -> Optional[np.ndarray]:
        return self.read_frame(self.time_to_frame(t))

    def read_frames(self, idxs: List[int], max_skip: int = 48) -> List[Optional[np.ndarray]]:
        out: List[Optional[np.ndarray]] = []
        last_idx: Optional[int] = None
        last_frame: Optional[np.ndarray] = None
        for idx in idxs:
            i = max(0, min(int(idx), self.n_frames - 1))
            if i != last_idx:
                gap = i - self._pos - 1
                if 0 < gap <= max_skip:
                    for _ in range(gap):
                        self.cap.grab()
                    self._pos += gap
                last_frame = self.read_frame(i)
                last_idx = i
            out.append(last_frame)
        return out

    def sample_frames(self, t0: float, t1: float, n: int) -> List[Tuple[float, np.ndarray]]:
        if n <= 0 or t1 <= t0:
            return []
        ts = np.linspace(t0, t1, n + 2)[1:-1] if n > 1 else [0.5 * (t0 + t1)]
        out: List[Tuple[float, np.ndarray]] = []
        for t in ts:
            fr = self.read_at_time(float(t))
            if fr is not None:
                out.append((float(t), fr))
        return out

    def close(self) -> None:
        self.cap.release()

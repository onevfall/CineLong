"""Track 1.4 — SyncNet + S3FD lip-sync confidence (LSE-C / LSE-D).

Follows the official ``joonson/syncnet_python`` pipeline on dialogue shot units
(25 fps resampling, S3FD face detection, minimum track length 25 frames,
minimum face size 64 px, 224x224 crops, 16 kHz MFCCs, ``vshift=15``).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..common.io import fnum
from ..common.manifest import Case
from ..common.media import FrameReader, extract_audio, load_wav
from ..common.paths import resolve_model_path
from ..common.timeline import ModelTimeline
from .shot_cut import shot_units

FPS = 25
AUDIO_SR = 16000
FACEDET_SCALE = 0.25
CONF_TH = 0.9
IOU_THR = 0.5
NUM_FAILED_DET = 25
CROP_SCALE = 0.4
VSHIFT = 15
BATCH = 20
MIN_TRACK = 25
MIN_FACE_SIZE = 64
READ_BLOCK = 64


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    xa = max(a[0], b[0])
    ya = max(a[1], b[1])
    xb = min(a[2], b[2])
    yb = min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(ua) if ua > 0 else 0.0


def track_shot(
    scenefaces: List[List[dict]],
    min_track: int = MIN_TRACK,
    min_face_size: int = MIN_FACE_SIZE,
) -> List[dict]:
    """Track faces across frames of a shot and linearly interpolate short detection gaps."""
    from scipy.interpolate import interp1d

    tracks: List[dict] = []
    while True:
        track: List[dict] = []
        for framefaces in scenefaces:
            for face in list(framefaces):
                if not track:
                    track.append(face)
                    framefaces.remove(face)
                elif face["frame"] - track[-1]["frame"] <= NUM_FAILED_DET:
                    if _iou(face["bbox"], track[-1]["bbox"]) > IOU_THR:
                        track.append(face)
                        framefaces.remove(face)
                        continue
                else:
                    break
        if not track:
            break
        if len(track) > min_track:
            fn = np.array([f["frame"] for f in track])
            bb = np.array([np.array(f["bbox"]) for f in track])
            fi = np.arange(fn[0], fn[-1] + 1)
            bbi = np.stack([interp1d(fn, bb[:, j])(fi) for j in range(4)], axis=1)
            mean_w = float(np.mean(bbi[:, 2] - bbi[:, 0]))
            mean_h = float(np.mean(bbi[:, 3] - bbi[:, 1]))
            if max(mean_w, mean_h) > min_face_size:
                tracks.append({"frame": fi, "bbox": bbi})
    return tracks


def crop_params(track: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy import signal

    b = track["bbox"]
    s = signal.medfilt(np.maximum(b[:, 3] - b[:, 1], b[:, 2] - b[:, 0]) / 2.0, kernel_size=13)
    y = signal.medfilt((b[:, 1] + b[:, 3]) / 2.0, kernel_size=13)
    x = signal.medfilt((b[:, 0] + b[:, 2]) / 2.0, kernel_size=13)
    return s, x, y


def crop_face(image: np.ndarray, bs: float, cx: float, cy: float) -> np.ndarray:
    import cv2

    cs = CROP_SCALE
    bsi = int(bs * (1 + 2 * cs))
    padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)), mode="constant", constant_values=(110, 110))
    my, mx = cy + bsi, cx + bsi
    face = padded[
        int(my - bs) : int(my + bs * (1 + 2 * cs)),
        int(mx - bs * (1 + cs)) : int(mx + bs * (1 + cs)),
    ]
    return cv2.resize(face, (224, 224))


class SyncNetLSE:
    """Wrapper around external ``joonson/syncnet_python`` + S3FD weights."""

    def __init__(self, device: str = "cuda", models_dir: Optional[str | Path] = None):
        import torch

        syncnet_src = Path(resolve_model_path("syncnet_src", models_dir=models_dir))
        s3fd_weight = Path(resolve_model_path("s3fd", models_dir=models_dir))
        syncnet_weight = Path(resolve_model_path("syncnet", models_dir=models_dir))
        for p, label in ((syncnet_src, "syncnet_src"), (s3fd_weight, "s3fd"), (syncnet_weight, "syncnet")):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing {label} asset at {p}. Download weights and set CINELONG_EVAL_MODELS_DIR "
                    f"(or CINELONG_MODEL_{label.upper()})."
                )

        if str(syncnet_src) not in sys.path:
            sys.path.insert(0, str(syncnet_src))

        import detectors.s3fd as s3fd

        s3fd.PATH_WEIGHT = str(s3fd_weight)
        from detectors import S3FD
        from SyncNetInstance import calc_pdist
        from SyncNetModel import S

        self.torch = torch
        self.device = device
        self.calc_pdist = calc_pdist
        self.det = S3FD(device=device)
        self.net = S(num_layers_in_fc_layers=1024)
        own = self.net.state_dict()
        state = torch.load(str(syncnet_weight), map_location="cpu", weights_only=True)
        for k, v in state.items():
            own[k].copy_(v)
        self.net.to(device).eval()

    def detect_faces(self, frame_bgr: np.ndarray, fidx: int) -> List[dict]:
        import cv2

        boxes = self.det.detect_faces(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), conf_th=CONF_TH, scales=[FACEDET_SCALE]
        )
        return [{"frame": fidx, "bbox": bb[:-1].tolist(), "conf": float(bb[-1])} for bb in boxes]

    def evaluate_track(self, crops: List[np.ndarray], audio_i16: np.ndarray) -> Optional[Tuple[int, float, float]]:
        import python_speech_features

        torch = self.torch
        im = np.transpose(np.expand_dims(np.stack(crops, axis=3), 0), (0, 3, 4, 1, 2))
        imtv = torch.from_numpy(im.astype(np.float32))
        mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio_i16, AUDIO_SR))])
        cct = torch.from_numpy(np.expand_dims(np.expand_dims(mfcc, 0), 0).astype(np.float32))
        lastframe = min(len(crops), math.floor(len(audio_i16) / 640)) - 5
        if lastframe < 1:
            return None
        im_feat, cc_feat = [], []
        with torch.no_grad():
            for i in range(0, lastframe, BATCH):
                r = range(i, min(lastframe, i + BATCH))
                im_feat.append(self.net.forward_lip(torch.cat([imtv[:, :, v : v + 5] for v in r], 0).to(self.device)).cpu())
                cc_feat.append(
                    self.net.forward_aud(torch.cat([cct[:, :, :, v * 4 : v * 4 + 20] for v in r], 0).to(self.device)).cpu()
                )
        dists = self.calc_pdist(torch.cat(im_feat, 0), torch.cat(cc_feat, 0), vshift=VSHIFT)
        mdist = torch.mean(torch.stack(dists, 1), 1)
        minval, minidx = torch.min(mdist, 0)
        return int(VSHIFT - minidx), float(torch.median(mdist) - minval), float(minval)


def evaluate_lse_c_case(
    case: Case,
    tl: ModelTimeline,
    sn: SyncNetLSE,
    det_cuts: Sequence[float],
) -> Tuple[List[dict], dict]:
    """Evaluate SyncNet LSE-C and LSE-D over dialogue shots of ``case``."""
    wav = extract_audio(tl.video, sr=AUDIO_SR)
    if wav is None:
        return [], {"case_id": case.case_id, "audio": False, "lse_c": None, "lse_d": None, "n_tracks": 0}
    x, sr = load_wav(wav)
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)

    units, info = shot_units(case, tl, det_cuts)
    dlg = {(ch.chunk_index, sh.index) for ch in case.chunks for sh in ch.shots if sh.dialogue}
    units = [u for u in units if (u["chunk_index"], u["manifest_shot"]) in dlg]

    reader = FrameReader(tl.video)
    rows: List[dict] = []
    n_short = 0
    try:
        for u in units:
            n = int(math.floor(u["dur"] * FPS))
            if n < MIN_TRACK:
                n_short += 1
                continue
            idx = [reader.time_to_frame(u["t0"] + k / FPS) for k in range(n)]
            faces: List[List[dict]] = []
            for s0 in range(0, n, READ_BLOCK):
                frs = reader.read_frames(idx[s0 : s0 + READ_BLOCK])
                faces += [sn.detect_faces(f, s0 + i) if f is not None else [] for i, f in enumerate(frs)]
            tracks = track_shot(faces)
            if not tracks:
                continue
            crops: List[List[np.ndarray]] = [[] for _ in tracks]
            params = [crop_params(tr) for tr in tracks]
            want = sorted({int(f) for tr in tracks for f in tr["frame"]})
            for s0 in range(0, len(want), READ_BLOCK):
                ks = want[s0 : s0 + READ_BLOCK]
                for k, fr in zip(ks, reader.read_frames([idx[k] for k in ks])):
                    for j, tr in enumerate(tracks):
                        i = k - int(tr["frame"][0])
                        if 0 <= i < len(tr["frame"]) and fr is not None:
                            s, cx, cy = params[j]
                            crops[j].append(crop_face(fr, float(s[i]), float(cx[i]), float(cy[i])))
            for j, tr in enumerate(tracks):
                a = int(round((u["t0"] + tr["frame"][0] / FPS) * sr))
                b = int(round((u["t0"] + (tr["frame"][-1] + 1) / FPS) * sr))
                res = sn.evaluate_track(crops[j], pcm[a : min(b, len(pcm))]) if len(crops[j]) == len(tr["frame"]) else None
                if res is None:
                    continue
                off, conf, dist = res
                bb = tr["bbox"]
                rows.append(
                    {
                        "case_id": case.case_id,
                        "unit": u["unit"],
                        "chunk_index": u["chunk_index"],
                        "manifest_shot": u["manifest_shot"],
                        "track": j,
                        "n_frames": len(tr["frame"]),
                        "t0": round(u["t0"] + tr["frame"][0] / FPS, 3),
                        "face_px": round(float(max(np.mean(bb[:, 2] - bb[:, 0]), np.mean(bb[:, 3] - bb[:, 1]))), 1),
                        "lse_c": fnum(conf),
                        "lse_d": fnum(dist),
                        "offset": off,
                    }
                )
    finally:
        reader.close()

    best = {}
    for r in rows:
        if r["unit"] not in best or r["lse_c"] > best[r["unit"]]["lse_c"]:
            best[r["unit"]] = r

    def _mean(vals):
        v = [x for x in vals if x is not None]
        return fnum(float(np.mean(v))) if v else None

    case_row = {
        "case_id": case.case_id,
        "audio": True,
        "lse_c": _mean([r["lse_c"] for r in rows]),
        "lse_d": _mean([r["lse_d"] for r in rows]),
        "lse_c_best": _mean([r["lse_c"] for r in best.values()]),
        "lse_d_best": _mean([r["lse_d"] for r in best.values()]),
        "n_tracks": len(rows),
        "n_dialogue_shots": len(units),
        "n_dialogue_shots_short": n_short,
        "n_dialogue_shots_with_track": len(best),
        "face_coverage": fnum(len(best) / len(units)) if units else None,
        "n_shots_dropped": info["n_dropped"],
        "n_chunks_unsplit": len(info["unsplit_chunks"]),
    }
    return rows, case_row

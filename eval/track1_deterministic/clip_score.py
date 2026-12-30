"""Track 1.3 — CLIP ViT-L/14 frame-text cosine similarity per scripted shot."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..common.io import fnum
from ..common.manifest import Case, sentences, shot_caption
from ..common.media import FrameReader
from ..common.paths import resolve_model_path
from ..common.timeline import ModelTimeline

N_FRAMES_PER_SHOT = 8


def manifest_shot_spans(case: Case, tl: ModelTimeline) -> List[dict]:
    """Return output-timeline spans and cleaned visual captions for every scripted shot."""
    out: List[dict] = []
    for ch in case.chunks:
        span = tl.chunk_span(ch.chunk_index)
        if span is None:
            continue
        starts = []
        for sh in ch.shots:
            s = tl.shot_start_out(ch.chunk_index, sh.index, sh.start_sec)
            starts.append(span[0] if s is None else s)
        for i, sh in enumerate(ch.shots):
            a = starts[i]
            b = min(starts[i + 1] if i + 1 < len(starts) else span[1], span[1])
            if b - a < 0.3:
                continue
            out.append(
                {
                    "chunk_index": ch.chunk_index,
                    "shot_index": sh.index,
                    "t0": float(a),
                    "t1": float(b),
                    "text": shot_caption(sh, ch),
                }
            )
    return out


class CLIPScorer:
    """CLIP ViT-L/14 image-text encoder."""

    def __init__(
        self,
        device: str = "cuda",
        models_dir: Optional[str | Path] = None,
        allow_hf_fallback: bool = True,
    ):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        model_ref = str(resolve_model_path("clip", models_dir=models_dir, allow_hf_fallback=allow_hf_fallback))
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = CLIPModel.from_pretrained(model_ref, torch_dtype=self.dtype).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_ref)

    def encode_images(self, frames_rgb: List[np.ndarray]) -> np.ndarray:
        from PIL import Image

        images = [Image.fromarray(f) for f in frames_rgb]
        with self.torch.no_grad():
            inp = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            feats = self.model.get_image_features(pixel_values=inp)
            feats = feats if isinstance(feats, self.torch.Tensor) else getattr(feats, "pooler_output", feats[0])
            feats = feats.float()
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        return feats.cpu().numpy()

    def encode_text(self, text: str) -> np.ndarray:
        sents = sentences(text) or [text or "a scene"]
        with self.torch.no_grad():
            tok = self.processor.tokenizer(
                sents, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            feats = self.model.get_text_features(**tok)
            feats = feats if isinstance(feats, self.torch.Tensor) else getattr(feats, "pooler_output", feats[0])
            feats = feats.float()
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        mean_feat = feats.cpu().numpy().mean(axis=0)
        return mean_feat / (np.linalg.norm(mean_feat) + 1e-8)


def evaluate_clip_case(case: Case, tl: ModelTimeline, scorer: CLIPScorer) -> Tuple[List[dict], dict]:
    """Compute CLIP ViT-L/14 frame-text cosine similarity across all scripted shots of ``case``."""
    reader = FrameReader(tl.video)
    unit_rows: List[dict] = []
    vals: List[float] = []
    try:
        for sp in manifest_shot_spans(case, tl):
            frames = [np.ascontiguousarray(fr[:, :, ::-1]) for _, fr in reader.sample_frames(sp["t0"], sp["t1"], N_FRAMES_PER_SHOT)]
            if not frames or not sp["text"]:
                continue
            img_feats = scorer.encode_images(frames)
            im = img_feats.mean(axis=0)
            im = im / (np.linalg.norm(im) + 1e-8)
            txt = scorer.encode_text(sp["text"])
            cos = float(im @ txt)
            vals.append(cos)
            unit_rows.append(
                {
                    "case_id": case.case_id,
                    "unit": f"c{sp['chunk_index']:02d}_m{sp['shot_index']:02d}",
                    "chunk_index": sp["chunk_index"],
                    "shot_index": sp["shot_index"],
                    "t0": round(sp["t0"], 3),
                    "t1": round(sp["t1"], 3),
                    "clip_score": fnum(cos),
                    "n_frames": len(frames),
                }
            )
    finally:
        reader.close()

    case_row = {
        "case_id": case.case_id,
        "clip_score": fnum(float(np.mean(vals))) if vals else None,
        "n_manifest_shots_scored": len(vals),
    }
    return unit_rows, case_row

"""CineLong pure-inference package for long-form audio-video generation on MiniMax-H3.

Implements shot boundary detection, CLIP + HPSv3 keyframe candidate extraction,
Goal-Driven Memory Agent (GDMA) history routing, lossless chunk-0 caching,
DiffSynth-Studio LoRA export, and multi-chunk autoregressive rollout.
"""

__all__ = [
    "chunk0_cache",
    "export_lora",
    "gdma_router",
    "hpsv3_server",
    "keyframe_candidates",
    "rollout",
    "shot_detect",
]

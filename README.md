# CineLong: Consistent Long-Horizon Multi-Shot Audio-Visual Generation

[Paper (arXiv)](https://arxiv.org/abs/2612.48799) · [Project Page](https://cinelong.github.io/project) · [Hugging Face Weights](https://huggingface.co/onevfall/CineLong)

---

**CineLong** extends **MiniMax-H3 (FL2VA)** to multi-minute, multi-shot audio-visual storytelling by combining:
- **Long-Term Memory (LTM)** with Timestamp-Aware RoPE (TA-RoPE) for recalling distant characters, voices, and scenes from sparse per-shot keyframes and full chunk audio;
- **Short-Term Memory (STM)** using a short audio-visual boundary tail from the preceding chunk for seamless cross-chunk motion and acoustic continuation;
- **Goal-Driven Memory Agent (GDMA)** for target-prompt-conditioned history retrieval at inference.

---

## Release Status

- [x] **Inference code** (`cinelong/`: GDMA router & multi-chunk rollout)
- [x] **Trained LoRA weights** (`cinelong_full_lora.safetensors`)
- [x] **Benchmarks & evaluation** (`CineLong-Bench` 30 + `Longer-15` & 4-track eval)
- [ ] **DiffSynth-Studio PR** (upstream integration)

---

## Repository Structure

```text
CineLong/
├── cinelong/                    # Inference app layer (GDMA router, candidate dedup, multi-chunk rollout)
├── benchmarks/                  # CineLong-Bench (30 x 10 chunks) & Longer-15 (5x30 + 10x20 chunks)
├── eval/                        # 4-track evaluation suite (Tracks 1-3: Table 1; Track 4: optional VBench)
├── scripts/                     # One-command rollout, evaluation, and report aggregation scripts
└── requirements-{infer,eval}.txt
```

---

## Environment Setup

Keep inference and evaluation in separate environments so dependencies never conflict:

### 1. Inference Environment (Required for Generation)

Python **3.12** (or 3.11) + PyTorch **>= 2.4** (CUDA 12.x) + `ffmpeg`:

```bash
conda create -n cinelong python=3.12 -y && conda activate cinelong

# Install DiffSynth-Studio (use the CineLong PR branch until merged upstream)
git clone -b feat/minimax-h3-cinelong https://github.com/<your-fork>/DiffSynth-Studio.git
pip install -e ./DiffSynth-Studio

# Install lightweight CineLong inference extras
pip install -r requirements-infer.txt
```

Recommended environment variables:

```bash
# Use PyTorch SDPA if FlashAttention is unavailable or hits CUDA ABI issues
export DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch

# Optional: switch DiffSynth model downloads from ModelScope (default) to Hugging Face
export DIFFSYNTH_DOWNLOAD_SOURCE=HuggingFace
```

### 2. Evaluation Environment (Only for Running Metrics)

Python **3.11** + `ffmpeg` / `ffprobe`:

```bash
conda create -n cinelong-eval python=3.11 -y && conda activate cinelong-eval
pip install -r requirements-eval.txt

# Optional: external official VBench for Track 4 (not vendored)
bash eval/track4_vbench/install_vbench.sh ./external/VBench
export VBENCH_REPO="$(pwd)/external/VBench"

# Optional: word-level probabilities for Track 2 cut-off word rate
# pip install faster-whisper>=1.0.3
```

---

## Weights

- **Base Model**: [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) (`FL2VA` partition)
- **CineLong LoRA**: [`cinelong_full_lora.safetensors`](https://huggingface.co/onevfall/CineLong) *(1.19 GB, DiffSynth-Studio BF16 LoRA; subject to the MiniMax H3 Community License — see the model card for checksums and terms)*

---

## Quick Start: Long-Horizon Audio-Video Generation

### A. Full CineLong Rollout with GDMA (Chunk + Keyframe Selection)

By default, `--memory-selection router` builds per-shot CLIP-L deduplicated candidates and uses **GDMA** to select both the retrieved history chunks (`K=2`) and one keyframe per shot (adjust `--vram-limit` or omit `--low-vram` according to your GPU memory):

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # or any OpenAI-compatible VLM gateway
export DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch

python -m cinelong.rollout \
  --csv benchmarks/cinelong_bench_30/rollout_chunk_level.csv \
  --cases classic_v2_001 \
  --lora-path /path/to/cinelong_full_lora.safetensors \
  --output-dir ./outputs/bench30 \
  --memory-selection router \
  --max-memory-chunks 2 \
  --tail-clips 1 \
  --router-backend openai_api \
  --router-model gemini-3.1-pro-preview \
  --router-parallel 8 \
  --low-vram \
  --vram-limit 64
```

### B. Recent + Midpoint (No-API Running)

```bash
bash scripts/run_infer_demo.sh /path/to/cinelong_full_lora.safetensors ./outputs/demo
```

See [`cinelong/README.md`](cinelong/README.md) for local Qwen-VL routing, deterministic `--replay-routing-dir`, optional `--hpsv3-url` candidate pre-filtering, and full CLI flags.

---

## Benchmarks Included

| Benchmark Flag | Directory | Cases | Chunks | Duration / Case | Recall Targets |
|---|---|---:|---:|---:|---|
| `--benchmark bench30` | [`benchmarks/cinelong_bench_30/`](benchmarks/cinelong_bench_30/) | 30 | 300 (10/case) | ~2.4 min | 30 BGR (10 cases), 52 SBR (11 cases) |
| `--benchmark longer15` | [`benchmarks/cinelong_longer_15/`](benchmarks/cinelong_longer_15/) | 15 | 350 (5×30 + 10×20) | 4.8–7.2 min | 35 BGR (15 within / 20 beyond) + 80 designed SBR (25 within / 55 beyond) + 15 controls |

---

## Evaluation

Both scripts run the main paper metrics (Table 1) by default with `--tracks 1,2,3`. These tracks do not require external VBench.

- **Track 1** (local deterministic, no API): `VC`, `Cut F1`, `SPR`, `CLIP`, `LSE-C`
- **Track 2** (MLLM + seam audio): `S-MLLM`, `AC`, `LJ`, `SG`
- **Track 3** (VLM recall): `BGR`, `SBR`

Pass `--tracks 1,2,3,4` with `VBENCH_REPO` set to also run Appendix Track 4 VBench `IQ / SBC / BGC`.

```bash
export CINELONG_EVAL_MODELS_DIR="/path/to/cinelong_eval_weights"

# Required only for judge tracks (Track 2 S-MLLM and Track 3 BGR/SBR):
export OPENAI_BASE_URL="https://your-openai-compatible-gateway/v1"
export OPENAI_API_KEY="your-api-key"
export CINELONG_VLM_MODEL="gemini-3.1-pro-preview"

# CineLong-Bench (30 prompts):
bash scripts/eval_bench30.sh \
  --rollout-dir ./outputs/bench30 \
  --output-dir ./eval_out/bench30 \
  --tracks 1,2,3 \
  --verify-frames \
  --check-media-delivery

# CineLong-Longer-15 (15 longer prompts):
bash scripts/eval_longer15.sh \
  --rollout-dir ./outputs/longer15 \
  --output-dir ./eval_out/longer15 \
  --tracks 1,2,3 \
  --verify-frames \
  --check-media-delivery

# Paired statistical comparison against a baseline CSV:
python3 scripts/aggregate_report.py \
  --eval-dir ./eval_out/bench30 \
  --reference-csv ./eval_out/baseline_bench30/per_case_all.csv
```

<details>
<summary>Per-Metric CLI & Appendix Metrics (Track 4 VBench in D.1, Track 2 audio in D.3)</summary>

All frame spans and seam timestamps are computed from actual per-slot `output_frames` in `rollout.json`, and `--verify-frames` enforces `sum(slot.output_frames) == ffprobe(rollout.mp4).nb_frames`.

| Paper Metric / Column | Scope | Dir | Track | Module / CLI | Notes |
|---|---|---|---|---|---|
| **Voice Consistency (VC)** | Table 1 | ↑ | Track 1 | `python -m eval.track1_deterministic.run_track1 --metrics vc` | TIGER-DnR dialogue stem + monotonic DP alignment + CAM++ cosine similarity |
| **Cut F1** (`@0.5s`) | Table 1 | ↑ | Track 1 | `python -m eval.track1_deterministic.run_track1 --metrics cut_f1` | `AdaptiveDetector(threshold=3.0, min_scene_len=12)`, case-wide Hungarian matching @ 0.5 s |
| **Speech Recall (SPR)** | Table 1 | ↑ | Track 1 | `python -m eval.track1_deterministic.run_track1 --metrics spr` | Whisper ASR + pooled token recall (`--whisper-model`, `--default-lang en`) |
| **CLIP Score** | Table 1 | ↑ | Track 1 | `python -m eval.track1_deterministic.run_track1 --metrics clip` | CLIP ViT-L/14 frame-text cosine similarity per scripted shot |
| **SyncNet LSE-C** | Table 1 | ↑ | Track 1 | `python -m eval.track1_deterministic.run_track1 --metrics lse_c` | SyncNet + S3FD on dialogue shots (25 fps, min 25 frames, min 64 px face) |
| **Audio Continuity (AC)** | Table 1 | ↑ | Track 2 | `python -m eval.track2_smllm_audio.run_track2 --skip-mllm` | 2 s pre-seam vs 2 s post-seam LAION-CLAP cosine similarity |
| **Loudness Jump (LJ) / Silence Gap (SG)** | Table 1 | ↓ | Track 2 | `python -m eval.track2_smllm_audio.run_track2 --skip-mllm` | 0.5 s pre/post seam loudness delta & seam silence drop-out |
| **S-MLLM** (MLLM-judged Script Semantics) | Table 1 | ↑ | Track 2 | `python -m eval.track2_smllm_audio.run_track2` | Chunks 1..N-1 re-encoded at 6 fps / 384 px with audio; OpenAI-compatible MLLM |
| **Background Recall (BGR)** | Table 1 | ↑ | Track 3 | `python -m eval.track3_recall.run_track3 --tasks bgr` | 480p muted clip pairs (`scene_return_v1` prompt) |
| **Subject Recall (SBR)** | Table 1 | ↑ | Track 3 | `python -m eval.track3_recall.run_track3 --tasks sbr` | 4 largest-face JPEG frames/side (`buffalo_l` CPU, `subject_v2` prompt) |
| **Imaging Quality (IQ)** | Appendix D.1 | ↑ | Track 4 | `python -m eval.track4_vbench.run_track4 --dims iq` | Shot-level MUSIQ-SPAQ / 100 via frame-exact ffmpeg slicing + external VBench |
| **Subject Consistency (SBC)** | Appendix D.1 | ↑ | Track 4 | `python -m eval.track4_vbench.run_track4 --dims sbc` | Shot-level DINO ViT-B/16 |
| **Background Consistency (BGC)** | Appendix D.1 | ↑ | Track 4 | `python -m eval.track4_vbench.run_track4 --dims bgc` | Shot-level CLIP ViT-B/32 |
| **Spectral Jump / Cut-off Words** | Appendix D.3 | ↓ | Track 2 | `python -m eval.track2_smllm_audio.run_track2 --skip-mllm [--with-cutoff-words]` | Additional boundary audio measurements (`Table D.2`) |

</details>

<details>
<summary>Evaluation Model Weights & Upstream Licenses (click to expand)</summary>

All metric weights resolve relative to `CINELONG_EVAL_MODELS_DIR` (with per-model overrides `CINELONG_MODEL_<UPPER_KEY>`). Several third-party evaluation checkpoints carry **non-commercial / research-only** terms; review each license before commercial use.

| Track | Metric | Weight Key | Upstream Source | Relative Path under `CINELONG_EVAL_MODELS_DIR` | License & Restrictions |
|---|---|---|---|---|---|
| Track 1 | Speech Recall (SPR) | `WHISPER_LARGE_V3_TURBO` | `https://huggingface.co/openai/whisper-large-v3-turbo` | `public_models/_eval_models/whisper-large-v3-turbo` | MIT |
| Track 1 / 2 | SPR (alt) / Cut-off Words | `WHISPER_LARGE_V3` | `https://huggingface.co/openai/whisper-large-v3` | `pretrained_model/whisper-large-v3` | MIT |
| Track 1 | CLIP Score | `CLIP` | `https://huggingface.co/openai/clip-vit-large-patch14` | `public_models/openai/clip-vit-large-patch14` | MIT |
| Track 1 | Voice Consistency (Sep) | `TIGER_DNR` | `https://huggingface.co/JusperLee/TIGER-DnR` | `public_models/JusperLee/TIGER-DnR` | MIT |
| Track 1 | Voice Consistency (Emb) | `CAMPPLUS` | `https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B` | `public_models/FunAudioLLM/CosyVoice2-0.5B/campplus.onnx` | Apache-2.0 |
| Track 1 | SyncNet LSE-C | `SYNCNET`, `S3FD`, `SYNCNET_SRC` | `https://huggingface.co/ByteDance/LatentSync-1.6` + `https://github.com/joonson/syncnet_python` | `pretrained_model/LatentSync-1.6/auxiliary/{syncnet_v2.model,sfd_face.pth}` | **Non-commercial / research-only** |
| Track 2 | Audio Continuity (AC) | `LAION_CLAP` | `https://huggingface.co/laion/clap-htsat-unfused` | `public_models/laion/clap-htsat-unfused` | **Non-commercial dataset caveats** |
| Track 3 | SBR Face Selection | `INSIGHTFACE_ROOT` | `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip` | `public_models/_eval_models/insightface_bl/models/buffalo_l/` | **Non-commercial / research-only** |
| Track 4 | VBench IQ / SBC / BGC | `VBENCH_CACHE` | `chaofengc/IQA-PyTorch`, `facebookresearch/dino`, OpenAI CLIP | `public_models/_eval_models/vbench/` | Apache-2.0 / MIT |

</details>

---

## Citation

```bibtex
@inproceedings{cinelong2027,
  title     = {CineLong: Consistent Long-Horizon Multi-Shot Audio-Visual Generation},
  author    = {Minghong Cai and Zhenhao Yang and Kaixin Ding and Xiao Fu and Peiwen Sun and Yilei Jiang and Yuang Ai and Jiadi You and Xuyuan Xiong and Kaiqi Liu and Chuang Yu and Xiangyu Yue},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

---

## Acknowledgements

Built on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). Evaluation integrates components from [VBench](https://github.com/Vchitect/VBench), [TIGER-DnR](https://huggingface.co/JusperLee/TIGER-DnR), [SyncNet](https://github.com/joonson/syncnet_python), and [LAION-CLAP](https://huggingface.co/laion/clap-htsat-unfused).

---

## License

- **Code**: [Apache 2.0](LICENSE)
- **Benchmarks**: [CC BY-NC-SA 4.0](benchmarks/LICENSE)
- **LoRA Weights**: MiniMax H3 Community License (see `LICENSE` and `NOTICE` on [Hugging Face](https://huggingface.co/onevfall/CineLong))

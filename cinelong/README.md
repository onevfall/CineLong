# CineLong Inference CLI Reference

The `cinelong/` package provides the full multi-chunk inference workflow on top of **DiffSynth-Studio (`MiniMaxH3Pipeline`)**:

- `python -m cinelong.rollout` — Multi-chunk audio-video rollout CLI (GDMA routing, heuristic policies, or offline route replay)
- `python -m cinelong.gdma_router` — Local Qwen-VL routing server (OpenAI-compatible client built into `rollout`)
- `python -m cinelong.hpsv3_server` — Optional isolated HPSv3 candidate pre-filter server (`127.0.0.1` default)
- `python -m cinelong.export_lora` — Convert LoRA checkpoints to standard DiffSynth-Studio `.safetensors` format

---

## 1. Installation

```bash
# Install DiffSynth-Studio (with CineLong pure-inference support) + CineLong extras
pip install -e /path/to/DiffSynth-Studio
pip install -r requirements-infer.txt

# Recommended runtime env vars
export DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch
# Overseas users: export DIFFSYNTH_DOWNLOAD_SOURCE=HuggingFace
```

---

## 2. Rollout Modes

### A. Full CineLong with GDMA (Chunk + Keyframe Selection, Default)

With `--memory-selection router`, CineLong automatically runs CLIP-L per-shot deduplication (`<= 12` candidates/chunk) and uses **GDMA** to select both the retrieved history chunks (`--max-memory-chunks 2`) and one keyframe per shot (`--keyframe-pick shot_agent`). Adjust `--vram-limit` or omit `--low-vram` according to your GPU memory.

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"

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

### B. Local Qwen-VL Router (No External API)

```bash
python -m cinelong.gdma_router \
  --model-path Qwen/Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 --port 8711

# Then pass to rollout:
# --router-backend local_vlm --local-router-url http://127.0.0.1:8711
```

### C. Deterministic Offline Route Replay

```bash
python -m cinelong.rollout \
  --csv benchmarks/cinelong_bench_30/rollout_chunk_level.csv \
  --cases classic_v2_001 \
  --base-model-dir /path/to/MiniMax-H3/FL2VA \
  --lora-path /path/to/cinelong_full_lora.safetensors \
  --replay-routing-dir /path/to/recorded_rollouts \
  --output-dir ./outputs/replay_check
```

### D. Optional: HPSv3 Candidate Pre-Filtering (Pre-GDMA Quality Pruning / `Random + HPSv3` Ablation)

In full CineLong, **GDMA** still performs both chunk selection and per-shot keyframe selection; HPSv3 is only an optional upstream pre-filter (Section 3.3 / Appendix B) that prunes low-quality frames (`> 1.5` below each shot's top score) from the CLIP-L candidate pool before GDMA sees them, or selects the top frame directly for the `Random + HPSv3` ablation (`--memory-selection random --keyframe-pick shot_top_quality`).

Because HPSv3 requires `transformers==4.51.x` (Qwen2-VL-7B), run `hpsv3_server` in a **separate venv** and pass `--hpsv3-url http://127.0.0.1:8712` to `cinelong.rollout`:

```bash
# In a dedicated `cinelong-hpsv3` venv:
python -m cinelong.hpsv3_server \
  --checkpoint /path/to/HPSv3.safetensors \
  --config /path/to/HPSv3_7B.yaml \
  --host 127.0.0.1 --port 8712
```

---

## 3. GDMA Router Behavior Notes

- `--router-temperature` is omitted from the JSON request by default (`None`), avoiding hangs on reasoning-enabled VLM endpoints when `temperature=0.0` is sent; pass `--router-temperature 0.0` explicitly to match the paper's router setting.
- `--router-parallel 8` scores candidate history chunks concurrently with deterministic ascending ordering.
- HTTP `400/401/403` fail fast; `408/429/5xx` retry with exponential backoff (`--router-max-retries 6`, `--router-timeout 300`).
- Each chunk assessment is persisted immediately to `routing/step_XX/chunk_YY.json`; resume strictly verifies `request.json` and backend SHA-256 parity before reusing `route.json`.
- Both full-VRAM and `--low-vram` modes apply CineLong LoRA via native DiffSynth **unfused hot-loading** (`enable_lora_hot_loading` + `load_lora(..., hotload=True)`), preserving exact BF16 numerical parity with zero PEFT dependency.

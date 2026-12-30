#!/usr/bin/env bash
# End-to-end CineLong evaluation entrypoint for cinelong_longer_15 (5x30 + 10x20 chunks, 4.8-7.2 min).
#
# Runs Tracks 1-3 by default (optional Track 4 VBench) on a Contract 2 rollout directory
# and merges all per-case outputs via scripts/aggregate_report.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

ROLLOUT_DIR=""
OUTPUT_DIR=""
TRACKS="1,2,3"
CASES=""
DEVICE="cuda"
MODELS_DIR="${CINELONG_EVAL_MODELS_DIR:-}"
VBENCH_DIR="${VBENCH_REPO:-}"
VLM_BASE_URL="${OPENAI_BASE_URL:-}"
VLM_MODEL="${CINELONG_VLM_MODEL:-}"
API_KEY_ENV="OPENAI_API_KEY"
VIDEO_FORMAT="image_url"
FRAME_FPS=""
WHISPER_MODEL="whisper-large-v3-turbo"
REFERENCE_CSV=""
SKIP_MLLM=0
DRY_RUN_PREP=0
CHECK_MEDIA=0
VERIFY_FRAMES=0

usage() {
  cat <<'EOF'
Usage: bash scripts/eval_longer15.sh --rollout-dir DIR --output-dir DIR [options]

Options:
  --rollout-dir DIR         Directory containing <case_id>/rollout.json + rollout.mp4 (required)
  --output-dir DIR          Root output directory for track1..track4 and summary reports (required)
  --tracks LIST             Comma-separated subset of tracks to run (default: 1,2,3; add 4 for optional VBench)
  --cases LIST              Optional comma-separated case IDs (e.g. original_v1_001,original_v1_008)
  --device DEV              Torch device for GPU tracks (default: cuda)
  --models-dir DIR          Path to downloaded evaluation weights (default: $CINELONG_EVAL_MODELS_DIR)
  --vbench-dir DIR          Path to externally installed VBench checkout (default: $VBENCH_REPO)
  --whisper-model MODEL     Whisper model for Track 1 SPR (default: whisper-large-v3-turbo)
  --vlm-base-url URL        OpenAI-compatible VLM base URL (default: $OPENAI_BASE_URL)
  --vlm-model MODEL         VLM judge model ID (default: $CINELONG_VLM_MODEL)
  --api-key-env VAR         Env var containing API key (default: OPENAI_API_KEY)
  --video-format FMT        Video payload format: image_url | video_url (default: image_url)
  --frame-fps FPS           Optional frame-sampling FPS for image-only VLM judges
  --skip-mllm               Run Track 2 offline boundary audio only (0 API calls)
  --dry-run-prep            Run Track 3 media prep only (0 API calls)
  --check-media-delivery    Send synthetic media delivery probe before VLM scoring
  --verify-frames           Assert ffprobe frame counts match rollout.json slots
  --reference-csv PATH      Optional reference per_case_all.csv for paired CIs + Holm correction
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rollout-dir) ROLLOUT_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --tracks) TRACKS="$2"; shift 2 ;;
    --cases) CASES="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --vbench-dir) VBENCH_DIR="$2"; shift 2 ;;
    --whisper-model) WHISPER_MODEL="$2"; shift 2 ;;
    --vlm-base-url) VLM_BASE_URL="$2"; shift 2 ;;
    --vlm-model) VLM_MODEL="$2"; shift 2 ;;
    --api-key-env) API_KEY_ENV="$2"; shift 2 ;;
    --video-format) VIDEO_FORMAT="$2"; shift 2 ;;
    --frame-fps) FRAME_FPS="$2"; shift 2 ;;
    --reference-csv) REFERENCE_CSV="$2"; shift 2 ;;
    --skip-mllm|--skip-vlm) SKIP_MLLM=1; shift ;;
    --dry-run-prep) DRY_RUN_PREP=1; shift ;;
    --check-media-delivery) CHECK_MEDIA=1; shift ;;
    --verify-frames) VERIFY_FRAMES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${ROLLOUT_DIR}" || -z "${OUTPUT_DIR}" ]]; then
  echo "Error: --rollout-dir and --output-dir are required." >&2
  usage >&2
  exit 2
fi

export TMPDIR="${TMPDIR:-/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg_cache}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

has_track() {
  [[ ",${TRACKS}," == *",$1,"* ]]
}

COMMON_ARGS=(--rollout-dir "${ROLLOUT_DIR}" --benchmark longer15)
[[ -n "${CASES}" ]] && COMMON_ARGS+=(--cases "${CASES}")
[[ -n "${MODELS_DIR}" ]] && COMMON_ARGS+=(--models-dir "${MODELS_DIR}")
[[ "${VERIFY_FRAMES}" -eq 1 ]] && COMMON_ARGS+=(--verify-frames)

VLM_ARGS=(--api-key-env "${API_KEY_ENV}" --video-format "${VIDEO_FORMAT}")
[[ -n "${VLM_BASE_URL}" ]] && VLM_ARGS+=(--base-url "${VLM_BASE_URL}")
[[ -n "${VLM_MODEL}" ]] && VLM_ARGS+=(--model "${VLM_MODEL}")
[[ -n "${FRAME_FPS}" ]] && VLM_ARGS+=(--frame-fps "${FRAME_FPS}")
[[ "${CHECK_MEDIA}" -eq 1 ]] && VLM_ARGS+=(--check-media-delivery)

mkdir -p "${OUTPUT_DIR}"

if has_track 1; then
  echo "[eval_longer15] Running Track 1 (Deterministic GPU/CPU metrics)..."
  "${PYTHON_BIN}" -m eval.track1_deterministic.run_track1 \
    "${COMMON_ARGS[@]}" \
    --output-dir "${OUTPUT_DIR}/track1" \
    --device "${DEVICE}" \
    --whisper-model "${WHISPER_MODEL}"
fi

if has_track 2; then
  echo "[eval_longer15] Running Track 2 (S-MLLM + Seam Audio Continuity & Boundary Metrics)..."
  T2_ARGS=("${COMMON_ARGS[@]}" --output-dir "${OUTPUT_DIR}/track2" --device "${DEVICE}" "${VLM_ARGS[@]}")
  [[ "${SKIP_MLLM}" -eq 1 ]] && T2_ARGS+=(--skip-mllm)
  "${PYTHON_BIN}" -m eval.track2_smllm_audio.run_track2 "${T2_ARGS[@]}"
fi

if has_track 3; then
  echo "[eval_longer15] Running Track 3 (Background Recall BGR + Subject Recall SBR)..."
  T3_ARGS=("${COMMON_ARGS[@]}" --output-dir "${OUTPUT_DIR}/track3" --tasks bgr,sbr "${VLM_ARGS[@]}")
  [[ -d "${OUTPUT_DIR}/track1" ]] && T3_ARGS+=(--track1-dir "${OUTPUT_DIR}/track1")
  [[ "${DRY_RUN_PREP}" -eq 1 ]] && T3_ARGS+=(--dry-run-prep)
  "${PYTHON_BIN}" -m eval.track3_recall.run_track3 "${T3_ARGS[@]}"
fi

if has_track 4; then
  echo "[eval_longer15] Running Track 4 (VBench Shot-Level IQ/SBC/BGC)..."
  T4_ARGS=("${COMMON_ARGS[@]}" --output-dir "${OUTPUT_DIR}/track4" --device "${DEVICE}")
  [[ -d "${OUTPUT_DIR}/track1" ]] && T4_ARGS+=(--track1-dir "${OUTPUT_DIR}/track1")
  [[ -n "${VBENCH_DIR}" ]] && T4_ARGS+=(--vbench-dir "${VBENCH_DIR}")
  "${PYTHON_BIN}" -m eval.track4_vbench.run_track4 "${T4_ARGS[@]}"
fi

echo "[eval_longer15] Aggregating reports..."
AGG_ARGS=(--eval-dir "${OUTPUT_DIR}")
[[ -n "${REFERENCE_CSV}" ]] && AGG_ARGS+=(--reference-csv "${REFERENCE_CSV}")
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/aggregate_report.py" "${AGG_ARGS[@]}"

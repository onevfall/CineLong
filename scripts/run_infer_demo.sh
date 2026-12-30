#!/usr/bin/env bash
set -euo pipefail

# 3-chunk Recent + Midpoint rollout (no VLM API required).
# Usage:
#   bash scripts/run_infer_demo.sh /path/to/cinelong_full_lora.safetensors [output_dir] [extra_rollout_args...]

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <lora_path> [output_dir] [extra_rollout_args...]" >&2
  exit 1
fi

LORA_PATH="$1"
OUT_DIR="${2:-./outputs/cinelong_demo}"
shift $(( $# >= 2 ? 2 : 1 ))

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DIFFSYNTH_ATTENTION_IMPLEMENTATION="${DIFFSYNTH_ATTENTION_IMPLEMENTATION:-torch}"

python3 -B -m cinelong.rollout \
  --csv "${REPO_ROOT}/benchmarks/cinelong_bench_30/rollout_chunk_level.csv" \
  --cases classic_v2_001 \
  --max-chunks 3 \
  --lora-path "${LORA_PATH}" \
  --output-dir "${OUT_DIR}" \
  --memory-selection recent \
  --keyframe-candidates none \
  --keyframe-pick shot_mid \
  --low-vram \
  --vram-limit 64 \
  "$@"

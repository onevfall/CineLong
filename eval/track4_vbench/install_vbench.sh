#!/usr/bin/env bash
# Install official VBench externally (outside this repository) at a pinned release.
#
# Keeping VBench external avoids vendoring upstream third-party components inside
# this Apache-2.0 repository. Track 4 only runs imaging_quality (MUSIQ),
# subject_consistency (DINO ViT-B/16), and background_consistency (CLIP ViT-B/32).
#
# Usage:
#   bash eval/track4_vbench/install_vbench.sh [TARGET_DIR]
#   VBENCH_REF=v0.1.5 bash eval/track4_vbench/install_vbench.sh ./external/VBench
set -euo pipefail

TARGET_DIR="${1:-./external/VBench}"
VBENCH_REPO_URL="${VBENCH_REPO_URL:-https://github.com/Vchitect/VBench.git}"
# Pinned official VBench release tag matching v0.1.5 (override with a full SHA if desired).
VBENCH_REF="${VBENCH_REF:-v0.1.5}"

export TMPDIR="${TMPDIR:-/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg_cache}"
export PYTHONDONTWRITEBYTECODE=1

echo "[install_vbench] Installing VBench (${VBENCH_REF}) into ${TARGET_DIR}"

if [ -d "${TARGET_DIR}/.git" ]; then
  echo "[install_vbench] Existing git repo found at ${TARGET_DIR}; fetching ${VBENCH_REF}"
  git -C "${TARGET_DIR}" fetch --tags origin
  git -C "${TARGET_DIR}" checkout "${VBENCH_REF}"
else
  mkdir -p "$(dirname "${TARGET_DIR}")"
  git clone "${VBENCH_REPO_URL}" "${TARGET_DIR}"
  git -C "${TARGET_DIR}" checkout "${VBENCH_REF}"
fi

COMMIT_SHA="$(git -C "${TARGET_DIR}" rev-parse HEAD)"
echo "[install_vbench] Checked out VBench commit: ${COMMIT_SHA}"

if [ "${VBENCH_PIP_INSTALL:-0}" = "1" ]; then
  echo "[install_vbench] Running pip install --no-deps -e ${TARGET_DIR}"
  python3 -m pip install --no-deps -e "${TARGET_DIR}"
else
  echo "[install_vbench] Pass --vbench-dir \"${TARGET_DIR}\" (or export VBENCH_REPO=\"${TARGET_DIR}\") to run_track4.py."
  echo "[install_vbench] Required runtime packages for IQ/SBC/BGC: torch, torchvision, timm, pyiqa, decord, openai-clip."
fi

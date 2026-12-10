#!/usr/bin/env bash
# Build a clean release archive for Zenodo or a journal supplement.
#
#   bash scripts/make_release_archive.sh [output-dir]
#
# The archive excludes Git, the local environment, data, checkpoints and runs.
# It includes the code, the frozen artifacts and the third-party source bundle.
set -euo pipefail
ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT="${1:-${ROOT}/release}"
NAME="single-point-bts-$(date -u +%Y%m%d)"
mkdir -p "$OUT"
cd "$ROOT"
tar --create --file "${OUT}/${NAME}.tar.gz" --gzip \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='.venv-preproc' \
  --exclude='env' \
  --exclude='data' \
  --exclude='runs' \
  --exclude='checkpoints' \
  --exclude='private' \
  --exclude='downloads' \
  --exclude='release' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.pt' \
  --exclude='*.nii.gz' \
  .
sha256sum "${OUT}/${NAME}.tar.gz" > "${OUT}/${NAME}.tar.gz.sha256"
echo "wrote ${OUT}/${NAME}.tar.gz"
du -h "${OUT}/${NAME}.tar.gz"

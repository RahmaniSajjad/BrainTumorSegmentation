#!/usr/bin/env bash
# Download BraTS 2021 (training, task 1) through the Kaggle mirror.
#
#   export KAGGLE_USERNAME=... KAGGLE_KEY=...
#   bash scripts/download_brats.sh [destination]
#
# The Synapse release is the canonical source:
#   https://www.synapse.org/Synapse:syn25829067
# Either way, the expected layout is documented in docs/DATA.md.
set -euo pipefail
ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DEST="${1:-${ROOT}/data/brats2021}"
PY="${BTS_PYTHON:-python3}"

if [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
  echo "Set KAGGLE_USERNAME and KAGGLE_KEY first, or download from Synapse." >&2
  echo "See docs/DATA.md." >&2
  exit 2
fi

mkdir -p "$DEST"
downloaded="$("$PY" "${ROOT}/scripts/dl_brats.py" | awk -F': ' '/DOWNLOADED_TO/ {print $2}')"
echo "downloaded to: $downloaded"
echo
echo "Next: move the per-patient folders into ${DEST} so that each contains"
echo "  BraTS2021_XXXXX_{t1,t1ce,t2,flair,seg}.nii.gz"
echo
echo "Then check the inventory:"
echo "  python3 scripts/stage_source_lock.py --verify-data-content"

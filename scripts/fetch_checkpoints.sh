#!/usr/bin/env bash
# Thin wrapper around scripts/fetch_checkpoints.py.
#
#   bash scripts/fetch_checkpoints.sh --verify-only
#   CHECKPOINT_ARCHIVE=/path/to/checkpoints.zip bash scripts/fetch_checkpoints.sh
set -euo pipefail
ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${BTS_PYTHON:-python3}"
exec "$PY" "${ROOT}/scripts/fetch_checkpoints.py" "$@"

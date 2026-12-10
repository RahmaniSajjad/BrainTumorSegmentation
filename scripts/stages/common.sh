#!/usr/bin/env bash
set -euo pipefail
ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${BTS_PYTHON:-${ROOT}/.venv/bin/python}"
TORCHRUN="${BTS_TORCHRUN:-${ROOT}/.venv/bin/torchrun}"
export BTS_ROOT="${ROOT}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs/logs/production runs/production/chunks runs/production/locks

stage_lock() {
  local name="$1"
  exec 9>"runs/production/locks/${name}.lock"
  flock -n 9 || { echo "Stage ${name} is already running" >&2; exit 2; }
}
verify_source() {
  if [[ "${SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT:-0}" == "1" ]]; then
    echo "FUSION SOURCE-DRIFT COMPATIBILITY MODE: upstream artifact identities retained"
  else
    "$PY" scripts/stage_source_lock.py
  fi
}
validate() {
  "$PY" scripts/validate_artifacts.py --stage "$1"
}

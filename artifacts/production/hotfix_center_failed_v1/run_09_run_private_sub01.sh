#!/usr/bin/env bash
# External launcher. It enables the runtime adapter only for validation-selected
# State 5 and verifies the pre-test State-5 validation/hotfix binding first.
set -euo pipefail
export SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT=1
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HOTFIX="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source scripts/stages/common.sh
SELECTED="$("$PY" -c 'import json; print(json.load(open("runs/metrics/prod_val_selection_lock.json"))["selected_state"])')"
if [[ "$SELECTED" == "state5" ]]; then
  "$PY" "$HOTFIX/bind_stage05_selection.py" --verify
  export SAM_BTS_CENTER_FAILED_HOTFIX=1
  export SAM_BTS_CENTER_FAILED_HOTFIX_DIR="$HOTFIX"
  export PYTHONPATH="$HOTFIX${PYTHONPATH:+:$PYTHONPATH}"
fi
exec bash "$ROOT/scripts/stages/09_run_private_sub01.sh"

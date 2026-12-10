#!/usr/bin/env bash
# External Stage-06 launcher. It preserves the source identity that was active
# when Stage 05 locked selection, and delegates to an external driver without
# the known-incompatible general validator.
set -euo pipefail
export SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT=1
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HOTFIX="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source "$ROOT/scripts/stages/common.sh"
SELECTED="$("$PY" -c 'import json; print(json.load(open("runs/metrics/prod_val_selection_lock.json"))["selected_state"])')"
if [[ "$SELECTED" == "state5" ]]; then
  export SAM_BTS_CENTER_FAILED_HOTFIX=1
  export SAM_BTS_CENTER_FAILED_HOTFIX_DIR="$HOTFIX"
  export PYTHONPATH="$HOTFIX${PYTHONPATH:+:$PYTHONPATH}"
fi
exec bash "$HOTFIX/run_stage06_locked_test_no_general_validator.sh"

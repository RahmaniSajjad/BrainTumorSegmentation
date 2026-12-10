#!/usr/bin/env bash
# Opt-in external launcher: state5 online packets receive the locked
# centre-failure repair, and source-drift compatibility follows prior Stage 06.
set -euo pipefail
export SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT=1
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HOTFIX="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source "$ROOT/scripts/stages/common.sh"
SELECTED="$("$PY" -c 'import json; print(json.load(open("runs/metrics/prod_val_selection_lock.json"))["selected_state"])')"
[[ "$SELECTED" == state5 ]] || { echo "shared launcher requires selected state5" >&2; exit 2; }
export SAM_BTS_CENTER_FAILED_HOTFIX=1
export SAM_BTS_CENTER_FAILED_HOTFIX_DIR="$HOTFIX"
export PYTHONPATH="$HOTFIX${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$HOTFIX/run_stage06_shared_lora_no_general_validator.sh"

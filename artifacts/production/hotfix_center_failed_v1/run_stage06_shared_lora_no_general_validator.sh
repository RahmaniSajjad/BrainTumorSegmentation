#!/usr/bin/env bash
# External, fail-closed Stage-06 driver with shared adapted central candidates.
# Source scripts remain untouched; this is an opt-in replacement for the
# previous no-general-validator driver.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HOTFIX="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source "$ROOT/scripts/stages/common.sh"
stage_lock 06_test
verify_source
LOCK=runs/metrics/prod_val_selection_lock.json
SELECTED=$("$PY" -c 'import json; print(json.load(open("runs/metrics/prod_val_selection_lock.json"))["selected_state"])')
[[ "$SELECTED" == state5 ]] || { echo "shared Stage-06 driver requires selected state5" >&2; exit 2; }
LORA=runs/checkpoints/lora_main/lora_best.pt
BASIC=runs/checkpoints/fusion_basic_main/fusion_final.pt
FULL=runs/checkpoints/fusion_full_main/fusion_final.pt
for p in "$LOCK" "$LORA" "$BASIC" "$FULL"; do [[ -f "$p" ]] || { echo "missing $p" >&2; exit 2; }; done
# Do not mix a previously started baseline/shared run with this fresh run.
if compgen -G 'runs/metrics/prod_test*.json' >/dev/null; then
  echo 'refusing existing canonical prod_test outputs; inspect/archive explicitly first' >&2
  exit 2
fi
"$PY" scripts/make_chunks.py --source test --n 4 --prefix runs/production/chunks/test

run_frozen_state2() {
  local -a pids=()
  for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/run_test.py --device cuda:0 --state frozen \
      --allow-nonselected --selection-lock "$LOCK" \
      --cases "runs/production/chunks/test_${gpu}.json" --tag "prod_test_state2_part${gpu}" \
      2>&1 | tee "runs/logs/production/06_prod_test_state2_gpu${gpu}.log" & pids+=("$!")
  done
  local rc=0 p
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  (( rc == 0 )) || { echo 'state2 worker failed' >&2; exit 1; }
}

run_shared_states345() {
  local -a pids=()
  for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$HOTFIX/run_test_shared_lora.py" --device cuda:0 \
      --lora-ckpt "$LORA" --basic-ckpt "$BASIC" --full-ckpt "$FULL" \
      --selection-lock "$LOCK" --cases "runs/production/chunks/test_${gpu}.json" \
      --tag-state3 "prod_test_state3_part${gpu}" \
      --tag-state4 "prod_test_state4_part${gpu}" \
      --tag-state5 "prod_test_part${gpu}" \
      2>&1 | tee "runs/logs/production/06_shared_states345_gpu${gpu}.log" & pids+=("$!")
  done
  local rc=0 p
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  (( rc == 0 )) || { echo 'shared state3/4/5 worker failed' >&2; exit 1; }
}

finalize_reference() {
  local state="$1" tag="prod_test_${1}"
  "$PY" scripts/finalize_evaluation.py --kind test --tag "$tag" --method-state "$state" \
    --selection-lock "$LOCK" --parts "runs/metrics/${tag}_part0.json" \
    "runs/metrics/${tag}_part1.json" "runs/metrics/${tag}_part2.json" \
    "runs/metrics/${tag}_part3.json" 2>&1 | tee "runs/logs/production/06_${tag}_finalize.log"
}

run_frozen_state2
run_shared_states345
finalize_reference state2
finalize_reference state3
finalize_reference state4
"$PY" scripts/finalize_evaluation.py --kind test --tag prod_test --method-state state5 \
  --selection-lock "$LOCK" --parts runs/metrics/prod_test_part0.json \
  runs/metrics/prod_test_part1.json runs/metrics/prod_test_part2.json \
  runs/metrics/prod_test_part3.json \
  --paired-reference state2=runs/metrics/prod_test_state2_all_records.json \
  --paired-reference state3=runs/metrics/prod_test_state3_all_records.json \
  --paired-reference state4=runs/metrics/prod_test_state4_all_records.json \
  2>&1 | tee runs/logs/production/06_test_finalize.log
printf '%s\n' 'STAGE 06 SHARED-LORA PASS'

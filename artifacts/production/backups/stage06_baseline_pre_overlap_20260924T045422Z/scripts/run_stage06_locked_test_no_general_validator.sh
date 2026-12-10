#!/usr/bin/env bash
# Locked primary test plus its three pre-specified paired references.
# No reference participates in selection: prod_val_selection_lock.json already
# fixes SELECTED before any test inference starts.
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$ROOT/scripts/stages/common.sh"
stage_lock 06_test
verify_source

LOCK=runs/metrics/prod_val_selection_lock.json
SELECTED=$("$PY" -c 'import json; print(json.load(open("runs/metrics/prod_val_selection_lock.json"))["selected_state"])')
LORA=runs/checkpoints/lora_main/lora_best.pt
"$PY" scripts/make_chunks.py --source test --n 4 --prefix runs/production/chunks/test

# Run one ladder state on all GPUs.  State 2--4 are required reference arms;
# state 5 is added only when validation selected it.  The selected arm retains
# the canonical prod_test tag consumed by downstream stages.
run_state() {
  local state="$1"
  local tag
  local -a method_args extra pids
  if [[ "$state" == "$SELECTED" ]]; then
    tag=prod_test
    extra=()
  else
    tag="prod_test_${state}"
    extra=(--allow-nonselected)
  fi
  case "$state" in
    state2) method_args=(--state frozen) ;;
    state3) method_args=(--state lora --lora-ckpt "$LORA") ;;
    state4) method_args=(--state fusion --lora-ckpt "$LORA" --fusion-ckpt runs/checkpoints/fusion_basic_main/fusion_final.pt) ;;
    state5) method_args=(--state fusion --lora-ckpt "$LORA" --fusion-ckpt runs/checkpoints/fusion_full_main/fusion_final.pt) ;;
    *) echo "Unsupported ladder state: $state" >&2; exit 2 ;;
  esac
  pids=()
  for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/run_test.py --device cuda:0 \
      "${method_args[@]}" "${extra[@]}" --selection-lock "$LOCK" \
      --cases "runs/production/chunks/test_${gpu}.json" --tag "${tag}_part${gpu}" \
      2>&1 | tee "runs/logs/production/06_${tag}_gpu${gpu}.log" & pids+=("$!")
  done
  local status=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  (( status == 0 )) || { echo "test worker failed for $state" >&2; exit 1; }
}

finalize_reference() {
  local state="$1" tag="prod_test_${1}"
  "$PY" scripts/finalize_evaluation.py --kind test --tag "$tag" \
    --method-state "$state" --selection-lock "$LOCK" \
    --parts "runs/metrics/${tag}_part0.json" "runs/metrics/${tag}_part1.json" \
    "runs/metrics/${tag}_part2.json" "runs/metrics/${tag}_part3.json" \
    2>&1 | tee "runs/logs/production/06_${tag}_finalize.log"
}

states=(state2 state3 state4)
if [[ "$SELECTED" == state5 ]]; then states+=(state5); fi
for state in "${states[@]}"; do run_state "$state"; done

# Finalize every non-selected arm first, then finalize the selected arm with
# exactly the three locked two-sided paired comparisons.  A selected reference
# arm is explicitly recorded as N/A instead of running a meaningless test.
for state in state2 state3 state4; do
  [[ "$state" == "$SELECTED" ]] || finalize_reference "$state"
done

paired=()
for state in state2 state3 state4; do
  if [[ "$state" == "$SELECTED" ]]; then
    paired+=(--paired-reference "${state}=SELF")
  else
    paired+=(--paired-reference "${state}=runs/metrics/prod_test_${state}_all_records.json")
  fi
done
"$PY" scripts/finalize_evaluation.py --kind test --tag prod_test \
  --method-state "$SELECTED" --selection-lock "$LOCK" \
  --parts runs/metrics/prod_test_part0.json runs/metrics/prod_test_part1.json \
  runs/metrics/prod_test_part2.json runs/metrics/prod_test_part3.json \
  "${paired[@]}" \
  2>&1 | tee runs/logs/production/06_test_finalize.log
printf '%s
' 'STAGE 06 PASS'

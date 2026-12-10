#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 08_sensitivity
verify_source
validate test
source scripts/stages/selected_state.sh
"$PY" scripts/make_chunks.py --source multiprompt_test --n 4 --prefix runs/production/chunks/sensitivity
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/run_sensitivity.py --device cuda:0 \
    "${STATE_ARGS[@]}" --selection-lock "$LOCK" --n-points 10 \
    --cases "runs/production/chunks/sensitivity_${gpu}.json" \
    --tag "prod_sensitivity_part${gpu}" \
    2>&1 | tee "runs/logs/production/08_sensitivity_gpu${gpu}.log" & pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'sensitivity worker failed' >&2; exit 1; }
"$PY" scripts/finalize_evaluation.py --kind sensitivity --tag prod_sensitivity \
  --selection-lock "$LOCK" --parts runs/metrics/prod_sensitivity_part0.json \
  runs/metrics/prod_sensitivity_part1.json runs/metrics/prod_sensitivity_part2.json \
  runs/metrics/prod_sensitivity_part3.json \
  2>&1 | tee runs/logs/production/08_sensitivity_finalize.log
validate sensitivity
printf '%s\n' 'STAGE 08 PASS'

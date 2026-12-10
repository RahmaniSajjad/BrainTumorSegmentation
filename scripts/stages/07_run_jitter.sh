#!/usr/bin/env bash
# Independent main-point ±2 mm evaluation.  This is separate from the
# 50×10 location-sensitivity stage and reruns the whole selected method.
source "$(dirname "$0")/common.sh"
stage_lock 07_jitter
verify_source
validate test
source scripts/stages/selected_state.sh
"$PY" scripts/make_chunks.py --source test --n 4 --prefix runs/production/chunks/jitter
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/run_jitter.py --device cuda:0 \
    "${STATE_ARGS[@]}" --selection-lock "$LOCK" \
    --cases "runs/production/chunks/jitter_${gpu}.json" --tag "prod_jitter_part${gpu}" \
    2>&1 | tee "runs/logs/production/07_jitter_gpu${gpu}.log" & pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'jitter worker failed' >&2; exit 1; }
"$PY" scripts/finalize_jitter.py --tag prod_jitter --selection-lock "$LOCK" \
  --parts runs/metrics/prod_jitter_part0.json runs/metrics/prod_jitter_part1.json \
  runs/metrics/prod_jitter_part2.json runs/metrics/prod_jitter_part3.json \
  2>&1 | tee runs/logs/production/07_jitter_finalize.log
validate jitter
printf '%s\n' 'STAGE 07 JITTER PASS'

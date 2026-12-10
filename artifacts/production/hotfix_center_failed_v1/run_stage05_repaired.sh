#!/usr/bin/env bash
# External Stage-05 launcher. State 5 validates against the same repaired
# validation stability bundle used for its Full Fusion training.
set -euo pipefail
export SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT=1
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HOTFIX="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source scripts/stages/common.sh
stage_lock 05_validation
verify_source
"$PY" "$HOTFIX/guard_stage05_fresh.py" --metrics runs/metrics
[[ -f "$HOTFIX/HOTFIX_LOCK.json" ]] || { echo 'Missing hotfix lock' >&2; exit 2; }
[[ -d "$HOTFIX/bundle/val" ]] || { echo 'Missing repaired validation bundle' >&2; exit 2; }
LORA=runs/checkpoints/lora_main/lora_best.pt
BASIC=runs/checkpoints/fusion_basic_main/fusion_final.pt
FULL=runs/checkpoints/fusion_full_main/fusion_final.pt
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/eval_frozen.py --device cuda:0 \
    --split val --cases "runs/production/chunks/val_${gpu}.json" \
    --tag "prod_frozen_val_part${gpu}" \
    2>&1 | tee "runs/logs/production/05_frozen_val_gpu${gpu}.log" & pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'frozen validation worker failed' >&2; exit 1; }
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/run_validation.py --device cuda:0 \
    --cases "runs/production/chunks/val_${gpu}.json" --tag "prod_val_part${gpu}" \
    --lora-ckpt "$LORA" --fusion-basic-ckpt "$BASIC" --fusion-full-ckpt "$FULL" \
    --lora-candidates runs/candidates/prod_lora_val \
    --stability-root "$HOTFIX/bundle/val" \
    2>&1 | tee "runs/logs/production/05_validation_gpu${gpu}.log" & pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'validation worker failed' >&2; exit 1; }
"$PY" scripts/run_validation.py --finalize --tag prod_val \
  --parts runs/metrics/prod_val_part0.json runs/metrics/prod_val_part1.json \
          runs/metrics/prod_val_part2.json runs/metrics/prod_val_part3.json \
  --lora-ckpt "$LORA" --fusion-basic-ckpt "$BASIC" --fusion-full-ckpt "$FULL" \
  --frozen-results runs/metrics/prod_frozen_val_part0_val.json \
                   runs/metrics/prod_frozen_val_part1_val.json \
                   runs/metrics/prod_frozen_val_part2_val.json \
                   runs/metrics/prod_frozen_val_part3_val.json \
  2>&1 | tee runs/logs/production/05_validation_finalize.log
"$PY" "$HOTFIX/bind_stage05_selection.py"
printf '%s\n' 'STAGE 05 HOTFIX PASS'

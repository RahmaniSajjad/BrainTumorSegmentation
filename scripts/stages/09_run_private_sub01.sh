#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 09_private
verify_source
validate sensitivity
source scripts/stages/selected_state.sh
if [[ -e runs/predictions/sub01_locked ]]; then
  echo 'Refusing to overwrite runs/predictions/sub01_locked' >&2; exit 2
fi
PRIVATE_ARGS=(--device cuda:0 --state both --lora-ckpt "$LORA" --selection-lock "$LOCK")
if [[ "$SELECTED" == state4 ]]; then
  PRIVATE_ARGS+=(--fusion-ckpt runs/checkpoints/fusion_basic_main/fusion_final.pt)
elif [[ "$SELECTED" == state5 ]]; then
  PRIVATE_ARGS+=(--fusion-ckpt runs/checkpoints/fusion_full_main/fusion_final.pt)
fi
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_sub01.py "${PRIVATE_ARGS[@]}" \
  2>&1 | tee runs/logs/production/09_private_sub01.log
validate private
printf '%s\n' 'STAGE 09 PASS'

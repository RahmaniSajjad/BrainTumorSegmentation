#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 01_lora
verify_source
OUT=runs/checkpoints/lora_main
RESUME=()
if [[ -f "$OUT/lora_auto.pt" ]]; then
  "$PY" scripts/stage_source_lock.py --provenance "$OUT/lora_run_config.json"
  RESUME=(--resume)
elif [[ -e "$OUT" ]] && [[ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]]; then
  echo "Refusing a non-resumable nonempty $OUT" >&2; exit 2
fi
CUDA_VISIBLE_DEVICES=0,1,2,3 "$TORCHRUN" --standalone --nproc_per_node=4 \
  src/sam21/lora.py --epochs 12 --patience 2 --lambda-dice 1 --lambda-bce 1 \
  --bptt-chunk-slices 4 --out-dir "$OUT" "${RESUME[@]}" \
  2>&1 | tee runs/logs/production/01_lora.log
validate lora
printf '%s\n' 'STAGE 01 PASS'

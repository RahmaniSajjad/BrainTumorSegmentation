#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 04_fusion
verify_source
validate stability-train
validate stability-val
BASIC=runs/checkpoints/fusion_basic_main
FULL=runs/checkpoints/fusion_full_main
resume_basic=(); resume_full=()
if [[ -f "$BASIC/fusion_auto.pt" ]]; then
  "$PY" scripts/stage_source_lock.py --provenance "$BASIC/fusion_run_config.json"
  resume_basic=(--resume)
elif [[ -e "$BASIC" ]] && [[ -n "$(find "$BASIC" -mindepth 1 -print -quit)" ]]; then
  echo "Refusing a non-resumable nonempty $BASIC" >&2; exit 2
fi
if [[ -f "$FULL/fusion_auto.pt" ]]; then
  "$PY" scripts/stage_source_lock.py --provenance "$FULL/fusion_run_config.json"
  resume_full=(--resume)
elif [[ -e "$FULL" ]] && [[ -n "$(find "$FULL" -mindepth 1 -print -quit)" ]]; then
  echo "Refusing a non-resumable nonempty $FULL" >&2; exit 2
fi
CUDA_VISIBLE_DEVICES=0 "$PY" src/sam21/fusion_train.py --device cuda:0 \
  --version basic --cand-tag prod_lora --epochs 12 --out-dir "$BASIC" \
  "${resume_basic[@]}" 2>&1 | tee runs/logs/production/04_fusion_basic.log & p0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" src/sam21/fusion_train.py --device cuda:0 \
  --version full --cand-tag prod_lora --epochs 12 --out-dir "$FULL" \
  "${resume_full[@]}" 2>&1 | tee runs/logs/production/04_fusion_full.log & p1=$!
status=0; wait "$p0" || status=1; wait "$p1" || status=1
(( status == 0 )) || { echo 'fusion training worker failed' >&2; exit 1; }
validate fusion
printf '%s\n' 'STAGE 04 PASS'

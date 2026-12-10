#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 03_stability
verify_source
validate candidates-train
validate candidates-val
CKPT=runs/checkpoints/lora_main/lora_best.pt
pids=()
for gpu in 0 1 2 3; do
  (
    CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/gen_stability.py --device cuda:0 \
      --lora-ckpt "$CKPT" --split train --n-points 2 \
      --cases "runs/production/chunks/train_${gpu}.json" --cand-tag prod_lora \
      2>&1 | tee "runs/logs/production/03_stability_train_gpu${gpu}.log"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/gen_stability.py --device cuda:0 \
      --lora-ckpt "$CKPT" --split val --n-points 2 \
      --cases "runs/production/chunks/val_${gpu}.json" --cand-tag prod_lora \
      2>&1 | tee "runs/logs/production/03_stability_val_gpu${gpu}.log"
  ) & pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'stability worker failed' >&2; exit 1; }
validate stability-train
validate stability-val
printf '%s\n' 'STAGE 03 PASS'

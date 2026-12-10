#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 02_candidates
verify_source
validate lora
CKPT=runs/checkpoints/lora_main/lora_best.pt
"$PY" scripts/make_chunks.py --source train --n 4 --prefix runs/production/chunks/train
"$PY" scripts/make_chunks.py --source val --n 4 --prefix runs/production/chunks/val
pids=()
for gpu in 0 1 2 3; do
  (
    CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/gen_candidates.py --device cuda:0 \
      --split train --n-points 2 --cases "runs/production/chunks/train_${gpu}.json" \
      --tag prod_lora --weights "$CKPT" \
      2>&1 | tee "runs/logs/production/02_candidates_train_gpu${gpu}.log"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" scripts/gen_candidates.py --device cuda:0 \
      --split val --n-points 2 --cases "runs/production/chunks/val_${gpu}.json" \
      --tag prod_lora --weights "$CKPT" \
      2>&1 | tee "runs/logs/production/02_candidates_val_gpu${gpu}.log"
  ) & pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'candidate worker failed' >&2; exit 1; }
validate candidates-train
validate candidates-val
printf '%s\n' 'STAGE 02 PASS'

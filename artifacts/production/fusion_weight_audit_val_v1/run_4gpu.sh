#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sajjad/sam_bts
D=runs/production/fusion_weight_audit_val_v1
PY=/workspace/sajjad/sjd_env/bin/python
mkdir -p runs/logs/production
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$D/weight_audit_worker.py" --device cuda:0 --part "$gpu" --cases "$D/chunks/part${gpu}.json" --output "$D/part${gpu}.json" 2>&1 | tee "runs/logs/production/fusion_weight_audit_gpu${gpu}.log" & pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
((status==0)) || { echo 'weight audit worker failed' >&2; exit 1; }
"$PY" "$D/finalize.py" | tee "runs/logs/production/fusion_weight_audit_finalize.log"
echo 'FUSION WEIGHT AUDIT PASS'

#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sajjad/sam_bts
D=runs/analysis/low_dice_state45_visuals_v1
PY=/workspace/sajjad/sjd_env/bin/python
"$PY" "$D/prepare_and_report.py"
pids=()
for gpu in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$D/worker.py" --device cuda:0 --part $((gpu-1)) --cases "$D/chunks/part$((gpu-1)).json" 2>&1 | tee "runs/logs/analysis_low_dice_visual_gpu${gpu}.log" & pids+=("$!")
done
status=0; for p in "${pids[@]}"; do wait "$p" || status=1; done
((status==0)) || { echo 'LOW-DICE VISUALIZATION WORKER FAILED' >&2; exit 1; }
"$PY" "$D/render.py" | tee runs/logs/analysis_low_dice_visual_render.log
echo 'LOW-DICE VISUALIZATION PASS'

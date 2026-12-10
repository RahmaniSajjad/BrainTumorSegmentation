#!/usr/bin/env bash
# External runner. Do not start until Stage 06 has passed and parity is recorded.
set -euo pipefail
ROOT=/workspace/sajjad/sam_bts
cd "$ROOT"
PY=/workspace/sajjad/sjd_env/bin/python
D=runs/production/combined_robustness50_v1
LOCK=runs/metrics/prod_val_selection_lock.json
[[ "$("$PY" -c "import json; print(json.load(open('$LOCK'))['selected_state'])")" == state5 ]] || { echo 'requires selected state5' >&2; exit 2; }
"$PY" "$D/verify_run_lock.py"
"$PY" "$D/make_chunks50.py"
pids=()
for gpu in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES=$gpu "$PY" "$D/run_combined.py" --device cuda:0 --cases "$D/chunks/part${gpu}.json" --selection-lock "$LOCK" --lora-ckpt runs/checkpoints/lora_main/lora_best.pt --basic-ckpt runs/checkpoints/fusion_basic_main/fusion_final.pt --full-ckpt runs/checkpoints/fusion_full_main/fusion_final.pt --jitter-tags "robust50_jitter_state3_part${gpu}" "robust50_jitter_state4_part${gpu}" "robust50_jitter_state5_part${gpu}" --sensitivity-tags "robust50_sensitivity_state3_part${gpu}" "robust50_sensitivity_state4_part${gpu}" "robust50_sensitivity_state5_part${gpu}" 2>&1 | tee "runs/logs/production/07_08_combined_gpu${gpu}.log" & pids+=("$!")
done
status=0;for x in "${pids[@]}";do wait "$x" || status=1;done
((status==0)) || { echo 'combined worker failed' >&2; exit 1; }
"$PY" "$D/finalize_combined.py" --root "$D"
printf '%s\n' 'STAGE 07/08 COMBINED-50 PASS'

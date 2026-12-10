#!/usr/bin/env bash
# Read-only diagnostic. It refuses to overlap a SAM/pipeline process and writes
# only beneath its own external run directory.
set -euo pipefail
ROOT=/workspace/sajjad/sam_bts
PY=/workspace/sajjad/sjd_env/bin/python
D="$ROOT/runs/production/candidate_diagnostics_val_v1"
cd "$ROOT"
# Avoid disk/CPU competition with an active pipeline inference/training process.
if pgrep -af '(fusion_train.py|lora.py|gen_candidates.py|gen_stability.py|run_sub01_all_states.py|run_sub01.py|run_combined.py|run_locked_test|run_jitter.py|run_sensitivity.py)' | grep -v "candidate_diagnostics" >/dev/null; then
  echo 'REFUSING: an active SAM/pipeline process exists; rerun after it finishes.' >&2
  exit 2
fi
"$PY" "$D/candidate_diagnostics.py" prepare --outdir "$D" --workers 4
pids=()
for part in 0 1 2 3; do
  nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$D/candidate_diagnostics.py" worker \
    --part "$part" --cases "$D/chunks/part${part}.json" --output "$D/part${part}.json" \
    2>&1 | tee "runs/logs/production/candidate_diagnostics_val_part${part}.log" & pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo 'candidate diagnostic worker failed' >&2; exit 1; }
"$PY" "$D/candidate_diagnostics.py" finalize --parts "$D"/part0.json "$D"/part1.json "$D"/part2.json "$D"/part3.json --output "$D/candidate_diagnostics_val_summary.json" \
  2>&1 | tee runs/logs/production/candidate_diagnostics_val_finalize.log
printf '%s\n' 'CANDIDATE DIAGNOSTICS: PASS'

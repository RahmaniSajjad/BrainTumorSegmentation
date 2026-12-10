#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sajjad/sam_bts
D=runs/production/fusion_uniform_train10_v1
PY=/workspace/sajjad/sjd_env/bin/python
mkdir -p runs/logs/production
# Refuse to contend with a live production inference/training process.
active=$(pgrep -af 'fusion_train.py|run_validation.py|run_jitter.py|run_sensitivity.py|run_sub01|combined_robustness|uniform_train[0-9]+.py train' || true)
if [[ -n "$active" ]]; then
  echo "Refusing to start: a production pipeline process is active:" >&2
  echo "$active" >&2
  exit 2
fi
"$PY" "$D/uniform_train10.py" selftest
"$PY" "$D/uniform_train10.py" prepare
# This is an isolated, diagnostic-only run. It reads production artifacts but
# writes only under $D and never changes a production checkpoint or selection.
CUDA_VISIBLE_DEVICES=0 "$PY" "$D/uniform_train10.py" train --device cuda:0 --prefetch-workers 2 2>&1 | tee runs/logs/production/uniform_train10_v1.log

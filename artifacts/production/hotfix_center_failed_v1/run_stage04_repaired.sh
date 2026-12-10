#!/usr/bin/env bash
# External Stage-04 launcher for hotfix_center_failed_v1.
# Resume-safe, sequential execution keeps the two Fusion arms below the
# cgroup memory limit.  It does not edit source or upstream artifacts.
set -euo pipefail
export SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT=1
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/stages/common.sh
stage_lock 04_fusion
verify_source
HOTFIX=runs/production/hotfix_center_failed_v1
[[ -f "$HOTFIX/HOTFIX_LOCK.json" ]] || { echo 'Missing hotfix lock' >&2; exit 2; }
[[ -d "$HOTFIX/bundle/train" ]] || { echo 'Missing repaired train bundle' >&2; exit 2; }
[[ -d "$HOTFIX/bundle/val" ]] || { echo 'Missing repaired val bundle' >&2; exit 2; }
BASIC=runs/checkpoints/fusion_basic_main
FULL=runs/checkpoints/fusion_full_main
for d in "$BASIC" "$FULL"; do
  [[ ! -e "$d/fusion_final.pt" ]] || { echo "Refusing completed output $d" >&2; exit 2; }
  [[ -f "$d/fusion_auto.pt" ]] || { echo "Missing resumable checkpoint $d/fusion_auto.pt" >&2; exit 2; }
done
# Each arm resumes epoch 2 from its verified epoch-1 checkpoint.  They run
# sequentially so only one bounded six-worker prefetch queue exists at once.
CUDA_VISIBLE_DEVICES=0 "$PY" src/sam21/fusion_train.py --device cuda:0 \
  --version basic --cand-tag prod_lora --prefetch-workers 6 --epochs 9 --out-dir "$BASIC" \
  --resume 2>&1 | tee -a runs/logs/production/04_fusion_basic.log
CUDA_VISIBLE_DEVICES=1 "$PY" src/sam21/fusion_train.py --device cuda:0 \
  --version full --cand-tag prod_lora --prefetch-workers 6 --epochs 9 --out-dir "$FULL" \
  --train-stability "$HOTFIX/bundle/train" --val-stability "$HOTFIX/bundle/val" \
  --resume 2>&1 | tee -a runs/logs/production/04_fusion_full.log
cp "$HOTFIX/HOTFIX_LOCK.json" "$FULL/HOTFIX_LOCK.json"
validate fusion
printf '%s\n' 'STAGE 04 HOTFIX PASS'

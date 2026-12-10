#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage_lock 00_preflight
"$PY" scripts/cleanup_invalid_artifacts.py --apply
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m data.make_manifest --phase all --workers 32
validate manifest
"$PY" -m compileall -q src scripts tests
CUDA_VISIBLE_DEVICES=0 "$PY" -m unittest discover -s tests -v 2>&1 | tee runs/logs/production/00_tests.log
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/test_modules.py 2>&1 | tee runs/logs/production/00_test_modules.log
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/test_fusion_train.py 2>&1 | tee runs/logs/production/00_test_fusion_train.log
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/benchmark_gate.py --device cuda:0 \
  2>&1 | tee runs/logs/production/00_benchmark.log
"$PY" -c 'import json; p="runs/metrics/benchmark_gate.json"; d=json.load(open(p)); assert d["n_prompts"]==10 and d["gate"]=="PASS", d'
"$PY" scripts/stage_source_lock.py --initialize
verify_source
printf '%s\n' 'STAGE 00 PASS'

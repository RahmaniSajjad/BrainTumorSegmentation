#!/usr/bin/env bash
LOCK=runs/metrics/prod_val_selection_lock.json
SELECTED=$("$PY" -c 'import json; print(json.load(open("runs/metrics/prod_val_selection_lock.json"))["selected_state"])')
LORA=runs/checkpoints/lora_main/lora_best.pt
case "$SELECTED" in
  state3) STATE_ARGS=(--state lora --lora-ckpt "$LORA") ;;
  state4) STATE_ARGS=(--state fusion --lora-ckpt "$LORA" --fusion-ckpt runs/checkpoints/fusion_basic_main/fusion_final.pt) ;;
  state5) STATE_ARGS=(--state fusion --lora-ckpt "$LORA" --fusion-ckpt runs/checkpoints/fusion_full_main/fusion_final.pt) ;;
  *) echo "Unsupported selected state: $SELECTED" >&2; exit 2 ;;
esac

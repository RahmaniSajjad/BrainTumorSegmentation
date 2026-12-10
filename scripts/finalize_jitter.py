#!/usr/bin/env python3
"""Strict merge and patient-level summary for independent ±2 mm jitter runs."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import MANIFEST_DIR, METRICS
from sam21 import metrics as M
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, evaluation_run_signature,
                              sha256, validate_locked_test_inputs)
from sam21.jitter import JITTER_LABELS, JITTER_SCHEMA_VERSION, named_offsets_mm
from sam21.provenance import write_runtime_record
from scripts.run_jitter import _jitter_signature


def atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, ensure_ascii=False, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_once_or_same(path, obj):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            if json.load(handle) != obj:
                raise SystemExit(f"finalized artifact already exists with different content: {path}")
        return
    atomic(path, obj)


def load_parts(paths):
    merged = {}
    for path in paths:
        if not os.path.isfile(path): raise SystemExit(f"missing part: {path}")
        with open(path, encoding="utf-8") as handle: part = json.load(handle)
        if not isinstance(part, dict): raise SystemExit(f"invalid part root: {path}")
        overlap = set(merged) & set(part)
        if overlap: raise SystemExit(f"overlapping cases in parts: {sorted(overlap)[:3]}")
        merged.update(part)
    return merged


def _desc(values):
    a = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(a): return None
    return {"n": int(len(a)), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "median": float(np.median(a)),
            "iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
            "range": [float(a.min()), float(a.max())]}


def expected_signature(lock_path, lock, manifest_hash, points_hash):
    hashes = lock["all_checkpoint_hashes"]
    state = lock["selected_state"]
    if state == "state3":
        base = evaluation_run_signature(lock_path, state, manifest_hash, points_hash,
                                        lora_sha256=hashes["lora"])
    elif state == "state4":
        base = evaluation_run_signature(lock_path, state, manifest_hash, points_hash,
                                        lora_sha256=hashes["lora"],
                                        fusion_sha256=hashes["fusion_basic"])
    elif state == "state5":
        base = evaluation_run_signature(lock_path, state, manifest_hash, points_hash,
                                        lora_sha256=hashes["lora"],
                                        fusion_sha256=hashes["fusion_full"])
    else:
        raise SystemExit(f"unsupported selected state: {state}")
    return _jitter_signature(base), base


def validate_merged(merged, expected, bank, signature):
    if set(merged) != set(expected):
        raise SystemExit(f"jitter coverage mismatch: missing={len(set(expected)-set(merged))} "
                         f"extra={len(set(merged)-set(expected))}")
    expected_offsets = dict(named_offsets_mm())
    for case in expected:
        rec = merged[case]
        if rec.get("jitter_schema_version") != JITTER_SCHEMA_VERSION or \
                rec.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION or \
                rec.get("run_signature") != signature:
            raise SystemExit(f"{case}: incompatible jitter record")
        mi = int(bank[case]["main_point_idx"])
        point = [int(x) for x in bank[case]["points"][mi]["ijk"]]
        if int(rec.get("point_bank_index", -1)) != mi or rec.get("central_point_ijk") != point:
            raise SystemExit(f"{case}: central point mismatch")
        central = rec.get("central")
        shifts = rec.get("shifts")
        if not isinstance(central, dict) or not isinstance(shifts, list) or len(shifts) != 6:
            raise SystemExit(f"{case}: expected central plus six shifts")
        if [x.get("label") for x in shifts] != list(JITTER_LABELS):
            raise SystemExit(f"{case}: shifted directions are not in locked order")
        for row in shifts:
            label = row["label"]
            if row.get("world_offset_mm") != list(expected_offsets[label]):
                raise SystemExit(f"{case}: wrong physical offset for {label}")
            for key in ("dice", "pred_volume_ml", "volume_delta_ml_vs_central",
                        "volume_rel_change_vs_central", "mask_dice_vs_central",
                        "dice_delta_vs_central"):
                if not np.isfinite(float(row.get(key, np.nan))):
                    raise SystemExit(f"{case}: nonfinite {key} for {label}")
            if not isinstance(row.get("shifted_point_outside_original_target"), bool):
                raise SystemExit(f"{case}: missing GT-exit diagnostic for {label}")


def summarize(merged, expected, bootstrap):
    flat = [row for case in expected for row in merged[case]["shifts"]]
    central = [merged[case]["central"] for case in expected]
    per_case = {}
    fields = ("dice", "dice_delta_vs_central", "pred_volume_ml",
              "volume_delta_ml_vs_central", "volume_rel_change_vs_central",
              "mask_dice_vs_central", "seconds")
    for case in expected:
        rows = merged[case]["shifts"]
        per_case[case] = {key: float(np.mean([r[key] for r in rows])) for key in fields}
        per_case[case]["shift_failure_rate"] = float(np.mean([r["failed"] for r in rows]))
        per_case[case]["outside_original_target_rate"] = float(np.mean(
            [r["shifted_point_outside_original_target"] for r in rows]))
    deltas = np.asarray([x["dice_delta_vs_central"] for x in per_case.values()])
    ci = M.bootstrap_ci(deltas, n_boot=bootstrap) if len(deltas) else None
    by_direction = {label: [r for r in flat if r["label"] == label]
                    for label in JITTER_LABELS}
    return {
        "kind": "jitter", "protocol": "selected-method-full-rerun-central-plus-six-physical-2mm",
        "n_complete_cases": len(expected), "n_shifted_runs": len(flat),
        "central": {"dice": _desc([r["dice"] for r in central]),
                    "pred_volume_ml": _desc([r["pred_volume_ml"] for r in central]),
                    "failure_rate": float(np.mean([r["failed"] for r in central]))},
        "shifted": {key: _desc([r[key] for r in flat]) for key in fields},
        "shifted_failure_rate": float(np.mean([r["failed"] for r in flat])),
        "shifted_point_outside_original_target_rate": float(np.mean(
            [r["shifted_point_outside_original_target"] for r in flat])),
        "point_collapsed_to_central_rate": float(np.mean(
            [r["point_collapsed_to_central"] for r in flat])),
        "per_case": per_case,
        "patient_mean_dice_delta_vs_central_bootstrap_ci95": (
            [ci["ci95_lo"], ci["ci95_hi"]] if ci else None),
        "by_direction": {label: {
            key: _desc([r[key] for r in rows]) for key in fields
        } | {"failure_rate": float(np.mean([r["failed"] for r in rows])),
             "outside_original_target_rate": float(np.mean(
                 [r["shifted_point_outside_original_target"] for r in rows]))}
            for label, rows in by_direction.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--selection-lock", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    if not os.path.isfile(args.selection_lock): raise SystemExit("selection lock missing")
    with open(args.selection_lock, encoding="utf-8") as handle: lock = json.load(handle)
    if lock.get("test_results_seen") is not False: raise SystemExit("selection lock is not pre-test")
    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    with open(manifest_path, encoding="utf-8") as handle: manifest = json.load(handle)
    with open(points_path, encoding="utf-8") as handle: bank = json.load(handle)
    manifest_hash, points_hash = validate_locked_test_inputs(lock, manifest_path, points_path)
    signature, base_signature = expected_signature(args.selection_lock, lock, manifest_hash, points_hash)
    expected = list(manifest["split"]["test"])
    merged = load_parts(args.parts)
    validate_merged(merged, expected, bank, signature)
    summary = summarize(merged, expected, args.bootstrap)
    out_records = os.path.join(METRICS, f"{args.tag}_all_records.json")
    write_once_or_same(out_records, merged)
    summary.update({"jitter_schema_version": JITTER_SCHEMA_VERSION,
                    "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                    "run_signature": signature, "base_evaluation_signature": base_signature,
                    "selected_state": lock["selected_state"],
                    "manifest_sha256": manifest_hash, "points_sha256": points_hash,
                    "selection_lock_sha256": sha256(args.selection_lock),
                    "records_sha256": sha256(out_records)})
    out_summary = os.path.join(METRICS, f"{args.tag}_summary.json")
    write_once_or_same(out_summary, summary)
    write_runtime_record(os.path.join(METRICS, f"{args.tag}_finalize_provenance.json"), ROOT,
                         args=args, extra={"run_signature": signature,
                                           "records_sha256": summary["records_sha256"],
                                           "n_complete_cases": len(expected)})
    print(f"[jitter-finalize] PASS n={len(expected)} shifted={len(expected)*6}")


if __name__ == "__main__": main()

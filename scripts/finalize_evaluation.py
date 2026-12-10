#!/usr/bin/env python3
"""Strictly merge parallel shards of the locked primary test evaluations."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Mapping

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import MANIFEST_DIR, METRICS
from sam21 import metrics as M
from sam21.evaluation import (
    EVALUATION_SCHEMA_VERSION, state_run_signature, sha256,
    validate_locked_test_inputs,
)
from sam21.provenance import write_runtime_record


def atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_once_or_same(path, obj):
    """Never silently replace a finalized artifact with different content."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            if json.load(handle) != obj:
                raise SystemExit(
                    f"finalized artifact already exists with different content: {path}")
        return
    atomic(path, obj)


def desc(records, key="dice"):
    values = np.asarray([
        record[key] for record in records
        if record.get(key) is not None and np.isfinite(record[key])
    ], dtype=float)
    if not len(values):
        return None
    return {
        "n": int(len(values)), "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "iqr": [float(np.percentile(values, 25)),
                float(np.percentile(values, 75))],
        "range": [float(values.min()), float(values.max())],
    }


def load_parts(paths):
    merged = {}
    for path in paths:
        if not os.path.isfile(path):
            raise SystemExit(f"missing part: {path}")
        with open(path, encoding="utf-8") as handle:
            part = json.load(handle)
        if not isinstance(part, dict):
            raise SystemExit(f"part root must be a mapping: {path}")
        overlap = set(merged) & set(part)
        if overlap:
            raise SystemExit(
                f"overlapping cases in parts: {sorted(overlap)[:3]}")
        merged.update(part)
    return merged


def _validate_record_identity(record, point, point_index, signature, case):
    if not isinstance(record, dict):
        raise SystemExit(f"record is not a mapping: {case}")
    if record.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION:
        raise SystemExit(f"bad schema: {case}")
    if record.get("run_signature") != signature:
        raise SystemExit(f"record does not belong to selected locked run: {case}")
    if int(point_index) != int(record.get(
            "point_bank_index", record.get("point_index", -1))):
        raise SystemExit(f"wrong point index: {case}")
    stored = record.get("point_ijk", record.get("ijk"))
    if stored != [int(x) for x in point["ijk"]]:
        raise SystemExit(f"wrong point coordinates: {case} p{point_index}")
    stored_type = record.get("point_type", record.get("type"))
    if stored_type != point.get("type"):
        raise SystemExit(f"wrong point type: {case} p{point_index}")
    if record.get("subregion") != point.get("subregion"):
        raise SystemExit(f"wrong point subregion: {case} p{point_index}")


def validate_merged(kind, merged, expected, bank, signature):
    if set(merged) != set(expected):
        missing = set(expected) - set(merged)
        extra = set(merged) - set(expected)
        raise SystemExit(
            f"coverage mismatch: missing={len(missing)} extra={len(extra)}")
    if kind == "test":
        for case in expected:
            record = merged[case]
            index = int(bank[case]["main_point_idx"])
            _validate_record_identity(
                record, bank[case]["points"][index], index, signature, case)
    else:
        for case in expected:
            rows = merged[case]
            if not isinstance(rows, list) or len(rows) != 10:
                raise SystemExit(f"wrong 10-point coverage: {case}")
            if [row.get("point_index") for row in rows] != list(range(10)):
                raise SystemExit(f"wrong 10-point order: {case}")
            for index, record in enumerate(rows):
                _validate_record_identity(
                    record, bank[case]["points"][index], index, signature, case)
                expected_distance = float(
                    bank[case]["points"][index]["dist_to_border_mm"])
                if not np.isclose(float(record.get("dist_to_border_mm", np.nan)),
                                  expected_distance, atol=1e-6):
                    raise SystemExit(
                        f"wrong distance-to-border: {case} p{index}")


def validate_reference(kind, reference, expected, bank, expected_signature=None):
    """Require exact paired coverage and, for test, the locked state identity."""
    if set(reference) != set(expected):
        raise SystemExit("comparison result does not cover expected cases exactly")
    if kind == "test":
        for case in expected:
            index = int(bank[case]["main_point_idx"])
            record = reference[case]
            if expected_signature is not None:
                _validate_record_identity(
                    record, bank[case]["points"][index], index,
                    expected_signature, case)
            if int(record.get("point_bank_index", -1)) != index:
                raise SystemExit(f"comparison main-point mismatch: {case}")
            if record.get("point_ijk") != bank[case]["points"][index]["ijk"]:
                raise SystemExit(f"comparison coordinate mismatch: {case}")
    else:
        for case in expected:
            rows = reference[case]
            if len(rows) != 10 or [row.get("point_index") for row in rows] != list(range(10)):
                raise SystemExit(f"comparison 10-point coverage mismatch: {case}")
            for index, row in enumerate(rows):
                if row.get("ijk") != bank[case]["points"][index]["ijk"]:
                    raise SystemExit(
                        f"comparison coordinate mismatch: {case} p{index}")




def _parse_paired_reference(spec: str) -> tuple[str, str]:
    """Parse ``stateN=records.json`` without accepting ambiguous inputs."""
    if "=" not in spec:
        raise SystemExit("paired reference must be stateN=path or stateN=SELF")
    state, path = spec.split("=", 1)
    if state not in ("state2", "state3", "state4") or not path:
        raise SystemExit("paired reference must name state2, state3, or state4")
    return state, path


def _comparison_key(state: str) -> str:
    labels = {
        "state2": "frozen_simple",
        "state3": "adapted_simple",
        "state4": "adapted_learned_basic",
    }
    return f"selected_vs_{labels[state]}"


def summarize_sensitivity(merged, expected, bootstrap):
    flat = [record for case in expected for record in merged[case]]
    dices = {case: [float(record["dice"]) for record in merged[case]]
             for case in expected}
    sensitivity = M.sensitivity_analysis(dices)
    successful = [record for record in flat if not record["failed"]]
    per_case = {}
    for case in expected:
        values = np.asarray(dices[case], dtype=float)
        per_case[case] = {
            "mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "median": float(np.median(values)),
            "iqr": [float(np.percentile(values, 25)),
                    float(np.percentile(values, 75))],
            "range": [float(values.min()), float(values.max())],
            "worst": float(values.min()),
            "failure_rate": float(np.mean(
                [record["failed"] for record in merged[case]])),
        }
    means = np.asarray([value["mean"] for value in per_case.values()])
    ci = M.bootstrap_ci(means, n_boot=bootstrap)
    metrics = (
        "dice", "iou", "sensitivity", "precision", "volume_rel_err",
        "pred_volume_ml", "gt_volume_ml", "hd95", "nsd",
        "drift_outside_extent_frac", "drift_max_mm", "seconds",
        "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes",
    )
    types = sorted({record["type"] for record in flat})
    subregions = sorted({record["subregion"] for record in flat})
    return {
        "sensitivity_including_failures": sensitivity,
        "n_complete_cases": len(expected), "n_prompts": len(flat),
        "patient_mean_bootstrap_ci95": [ci["ci95_lo"], ci["ci95_hi"]],
        "per_case": per_case,
        "by_point_type": {
            key: desc([record for record in flat if record["type"] == key])
            for key in types},
        "by_subregion": {
            key: desc([record for record in flat
                       if record["subregion"] == key])
            for key in subregions},
        "distance_to_border_mm": desc(flat, "dist_to_border_mm"),
        "failure_rate": float(np.mean([record["failed"] for record in flat])),
        "all_prompts_metrics": {key: desc(flat, key) for key in metrics},
        "successful_only_sensitivity": {
            "n": len(successful),
            "metrics": {key: desc(successful, key) for key in metrics}},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["test", "sensitivity"], required=True)
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--selection-lock", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--compare-with",
                        help="legacy one-reference comparison; retained for sensitivity")
    parser.add_argument("--paired-reference", action="append", default=[],
                        help="test comparison: state2|state3|state4=records.json; use SELF for a self-comparison")
    parser.add_argument("--method-state", choices=("state2", "state3", "state4", "state5"),
                        help="locked ladder state represented by these shards; defaults to selected state")
    args = parser.parse_args()

    if not os.path.isfile(args.selection_lock):
        raise SystemExit("selection lock missing")
    with open(args.selection_lock, encoding="utf-8") as handle:
        lock = json.load(handle)
    if lock.get("test_results_seen") is not False:
        raise SystemExit("selection lock is not pre-test")

    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(points_path, encoding="utf-8") as handle:
        bank = json.load(handle)
    manifest_hash, points_hash = validate_locked_test_inputs(
        lock, manifest_path, points_path)
    method_state = args.method_state or lock["selected_state"]
    if args.kind != "test" and method_state != lock["selected_state"]:
        raise SystemExit("only test supports a non-selected ladder state")
    signature = state_run_signature(
        args.selection_lock, lock, manifest_hash, points_hash, method_state)
    expected = (list(manifest["split"]["test"])
                if args.kind == "test"
                else list(manifest["multiprompt_test"]))
    if len(expected) != len(set(expected)):
        raise SystemExit("locked expected case list contains duplicates")

    merged = load_parts(args.parts)
    validate_merged(args.kind, merged, expected, bank, signature)

    merged_path = os.path.join(METRICS, f"{args.tag}_all_records.json")
    if args.kind == "test":
        summary = M.aggregate_records(merged, n_boot=args.bootstrap)
    else:
        summary = summarize_sensitivity(merged, expected, args.bootstrap)

    if args.compare_with:
        if args.paired_reference:
            raise SystemExit("--compare-with and --paired-reference cannot be combined")
        if not os.path.isfile(args.compare_with):
            raise SystemExit(f"missing comparison result: {args.compare_with}")
        with open(args.compare_with, encoding="utf-8") as handle:
            reference = json.load(handle)
        validate_reference(args.kind, reference, expected, bank)
        if args.kind == "test":
            left = summary["per_case_dice"]
            right = {case: float(reference[case]["dice"]) for case in expected}
        else:
            left = {case: value["mean"]
                    for case, value in summary["per_case"].items()}
            right = {case: float(np.mean(
                [record["dice"] for record in reference[case]]))
                for case in expected}
        summary["paired_wilcoxon_vs"] = {
            "path": os.path.abspath(args.compare_with),
            "sha256": sha256(args.compare_with),
            **M.paired_wilcoxon(left, right),
        }
    if args.paired_reference:
        if args.kind != "test":
            raise SystemExit("--paired-reference is only valid for test")
        if method_state != lock["selected_state"]:
            raise SystemExit("paired comparisons must finalize the selected test output")
        paired = {}
        seen_states = set()
        for spec in args.paired_reference:
            reference_state, reference_path = _parse_paired_reference(spec)
            if reference_state in seen_states:
                raise SystemExit(f"duplicate paired reference: {reference_state}")
            seen_states.add(reference_state)
            key = _comparison_key(reference_state)
            if reference_state == method_state:
                if reference_path != "SELF":
                    raise SystemExit(
                        f"{reference_state} is the selected state; mark its comparison SELF")
                paired[key] = {
                    "status": "not_applicable_self_comparison",
                    "selected_method_state": method_state,
                    "reference_method_state": reference_state,
                    "reason": "selected method and reference are identical",
                }
                continue
            if reference_path == "SELF" or not os.path.isfile(reference_path):
                raise SystemExit(f"missing paired reference for {reference_state}: {reference_path}")
            with open(reference_path, encoding="utf-8") as handle:
                reference = json.load(handle)
            expected_signature = state_run_signature(
                args.selection_lock, lock, manifest_hash, points_hash,
                reference_state)
            validate_reference("test", reference, expected, bank,
                               expected_signature=expected_signature)
            right = {case: float(reference[case]["dice"]) for case in expected}
            paired[key] = {
                "status": "computed",
                "selected_method_state": method_state,
                "reference_method_state": reference_state,
                "path": os.path.abspath(reference_path),
                "sha256": sha256(reference_path),
                "alternative": "two-sided",
                **M.paired_wilcoxon(summary["per_case_dice"], right),
            }
        required = {"state2", "state3", "state4"}
        if seen_states != required:
            raise SystemExit("paired test finalization requires state2, state3, and state4")
        summary["paired_patient_wilcoxon"] = paired

    summary.update({
        "kind": args.kind,
        "method_state": method_state,
        "selected_state": lock["selected_state"],
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "run_signature": signature,
        "manifest_sha256": manifest_hash,
        "points_sha256": points_hash,
        "selection_lock_path": os.path.abspath(args.selection_lock),
        "selection_lock_sha256": sha256(args.selection_lock),
    })
    write_once_or_same(merged_path, merged)
    summary["records_sha256"] = sha256(merged_path)
    summary_path = os.path.join(METRICS, f"{args.tag}_summary.json")
    write_once_or_same(summary_path, summary)
    write_runtime_record(
        os.path.join(METRICS, f"{args.tag}_finalize_provenance.json"),
        ROOT, args=args,
        extra={"records_sha256": sha256(merged_path),
               "summary_sha256": sha256(summary_path),
               "run_signature": signature})
    print(f"[finalize] {args.kind}: {len(expected)} cases -> {summary_path}",
          flush=True)


if __name__ == "__main__":
    main()

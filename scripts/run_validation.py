#!/usr/bin/env python3
"""Locked two-prompt validation and pre-test state selection.

Evaluation reads saved frozen/adapted candidate packets and saved stability
features; it never reruns SAM.  Independent parts can run on separate GPUs.
Finalization rejects incomplete/overlapping parts, summarizes states 1--5 at
patient level, and selects only among states 3--5 before any test inference.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import BRATS_ROOT, CANDIDATES, MANIFEST_DIR, METRICS, MODALITIES, VIEWS
from sam21 import metrics as M
from sam21.core import postprocess, wt_and_component
from sam21.evaluation import (learned_fusion, load_fusion_checkpoint,
                              memory_snapshot, reset_peak_memory, sha256)
from sam21.fusion_inputs import (load_candidate_npz, load_stability,
                                 select_boundary_inner_indices)
from sam21.provenance import write_runtime_record

SCHEMA = 2


def _atomic_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _json_sha256(value):
    encoded = json.dumps(value, indent=1, ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_file(path, label):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"missing {label}: {path}")


def _require_dir(path, label):
    if not path or not os.path.isdir(path):
        raise SystemExit(f"missing {label}: {path}")


def _packet(root, case, point_index):
    return os.path.join(root, case, f"p{point_index:02d}.npz")


def _score_probability(prob, point, gt, sampling):
    mask, failed = postprocess(prob, point)
    return M.full_metrics(mask, gt, bool(failed), sampling=sampling)


def _checkpoint_signature(lora, basic, full):
    values = {"lora": sha256(lora), "fusion_basic": sha256(basic),
              "fusion_full": sha256(full)}
    payload = "\n".join(values[k] for k in
                         ("lora", "fusion_basic", "fusion_full"))
    values["combined"] = hashlib.sha256(payload.encode()).hexdigest()
    return values


def _select_state(summaries):
    """Locked rule: Dice, then successful HD95, then lower method cost."""
    cost_rank = {"state3": 0, "state4": 1, "state5": 2}
    def key(state):
        summary = summaries[state]
        hd = summary["patient_mean_hd95_successful"]
        return (-summary["patient_mean_dice"],
                float("inf") if hd is None else hd, cost_rank[state])
    return min(("state3", "state4", "state5"), key=key)


def evaluate(args):
    for path, label in ((args.lora_ckpt, "LoRA checkpoint"),
                        (args.fusion_basic_ckpt, "basic fusion checkpoint"),
                        (args.fusion_full_ckpt, "full fusion checkpoint")):
        _require_file(path, label)
    for path, label in ((args.lora_candidates, "adapted candidate root"),
                        (args.stability_root, "stability root")):
        _require_dir(path, label)

    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_val.json")
    manifest = json.load(open(manifest_path))
    bank = json.load(open(points_path))
    locked = list(manifest["split"]["val"])
    cases = json.load(open(args.cases)) if args.cases else locked
    if len(cases) != len(set(cases)) or set(cases) - set(locked):
        raise SystemExit("validation case list must be a unique subset of locked val")

    basic_net, basic_meta = load_fusion_checkpoint(args.fusion_basic_ckpt,
                                                    args.device)
    full_net, full_meta = load_fusion_checkpoint(args.fusion_full_ckpt,
                                                  args.device)
    if bool(basic_net.use_stability):
        raise SystemExit("basic fusion checkpoint unexpectedly uses stability")
    if not bool(full_net.use_stability):
        raise SystemExit("full fusion checkpoint lacks stability")

    signature = _checkpoint_signature(args.lora_ckpt, args.fusion_basic_ckpt,
                                      args.fusion_full_ckpt)
    tag = args.tag
    out_path = os.path.join(METRICS, f"{tag}.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    stale = [case for case, records in results.items()
             if any(r.get("validation_schema_version") != SCHEMA or
                    r.get("checkpoint_signature") != signature["combined"]
                    for r in records)]
    if stale:
        raise SystemExit(f"stale/incompatible records under tag {tag}: {len(stale)}")

    write_runtime_record(
        os.path.join(METRICS, f"{tag}_provenance.json"), ROOT, args=args,
        extra={"validation_schema_version": SCHEMA,
               "checkpoint_hashes": signature,
               "manifest_sha256": sha256(manifest_path),
               "points_sha256": sha256(points_path),
               "locked_n_val": len(locked), "requested_cases": cases,
               "candidate_roots": {
                   "adapted": os.path.abspath(args.lora_candidates),
                   "stability": os.path.abspath(args.stability_root)}})

    for ci, case in enumerate(cases):
        expected_indices = list(select_boundary_inner_indices(bank[case]))
        existing = results.get(case, [])
        if [r.get("point_bank_index") for r in existing] == expected_indices:
            continue
        if existing:
            raise SystemExit(f"partial or wrong point order for {case}; use a fresh tag")

        seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
        seg = seg_nii.get_fdata().astype(np.uint8)
        sampling = tuple(float(x) for x in seg_nii.header.get_zooms()[:3])
        records = []
        for point_index in expected_indices:
            point_record = bank[case]["points"][point_index]
            point = tuple(int(x) for x in point_record["ijk"])
            gt = wt_and_component(seg, point)
            if gt is None:
                raise RuntimeError(f"locked validation point outside WT: {case} p{point_index}")

            adapted, adapted_quality, stored_adapted = load_candidate_npz(
                _packet(args.lora_candidates, case, point_index),
                expected_bank_index=point_index)
            if stored_adapted != point:
                raise RuntimeError(f"candidate point mismatch: {case} p{point_index}")
            stability = load_stability(
                _packet(args.stability_root, case, point_index),
                expected_bank_index=point_index, expected_point=point)

            state3 = _score_probability(
                np.mean([adapted[m][v] for m in MODALITIES for v in VIEWS], axis=0),
                point, gt, sampling)

            learned = {}
            for state_name, net, packet in (("state4", basic_net, None),
                                            ("state5", full_net, stability)):
                reset_peak_memory(args.device)
                started = time.perf_counter()
                prob, diagnostics = learned_fusion(
                    net, adapted, adapted_quality, point, seg_nii,
                    device=args.device, stability=packet)
                elapsed = time.perf_counter() - started
                scored = _score_probability(prob, point, gt, sampling)
                scored.update({"seconds_fusion_only": float(elapsed),
                               **memory_snapshot(args.device)})
                learned[state_name] = scored

            record = {
                "validation_schema_version": SCHEMA,
                "checkpoint_signature": signature["combined"],
                "point_bank_index": int(point_index), "point_ijk": list(point),
                "point_type": point_record["type"],
                "subregion": point_record["subregion"],
                "state3": state3, "state4": learned["state4"],
                "state5": learned["state5"]}
            records.append(record)
            results[case] = records
            _atomic_json(out_path, results)
            print(f"[val] {ci+1}/{len(cases)} {case} p{point_index}: "
                  f"s3={state3['dice']:.4f} s4={learned['state4']['dice']:.4f} "
                  f"s5={learned['state5']['dice']:.4f}", flush=True)
    print(f"[val] DONE part {tag}: {len(results)} cases", flush=True)


def _case_metric(records, state, metric):
    values = [record[state].get(metric) for record in records]
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(values)) if values else None


def _summarize_state(merged, state, n_boot):
    dice = {case: _case_metric(records, state, "dice")
            for case, records in merged.items()}
    hd = {case: _case_metric(records, state, "hd95")
          for case, records in merged.items()}
    dice_values = np.asarray(list(dice.values()), float)
    ci = M.bootstrap_ci(dice_values, n_boot=n_boot)
    failures = [record[state]["failed"] for records in merged.values()
                for record in records]
    hd_values = [value for value in hd.values() if value is not None]
    return {"n_cases": len(dice), "n_prompts": 2 * len(dice),
            "patient_mean_dice": float(dice_values.mean()),
            "patient_mean_dice_std": float(dice_values.std(ddof=1)),
            "patient_mean_dice_ci95": [ci["ci95_lo"], ci["ci95_hi"]],
            "patient_mean_hd95_successful": (float(np.mean(hd_values))
                                               if hd_values else None),
            "n_cases_with_successful_hd95": len(hd_values),
            "prompt_failure_rate": float(np.mean(failures)),
            "per_case_dice": dice, "per_case_hd95": hd}


def finalize(args):
    if not args.parts:
        raise SystemExit("--parts is required with --finalize")
    for path in args.parts:
        _require_file(path, "validation part")
    for path, label in ((args.lora_ckpt, "LoRA checkpoint"),
                        (args.fusion_basic_ckpt, "basic fusion checkpoint"),
                        (args.fusion_full_ckpt, "full fusion checkpoint")):
        _require_file(path, label)
    signature = _checkpoint_signature(args.lora_ckpt, args.fusion_basic_ckpt,
                                      args.fusion_full_ckpt)
    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_val.json")
    manifest = json.load(open(manifest_path))
    bank = json.load(open(points_path))
    locked = list(manifest["split"]["val"])
    merged = {}
    for path in args.parts:
        part = json.load(open(path))
        overlap = set(merged) & set(part)
        if overlap:
            raise SystemExit(f"overlapping validation parts: {sorted(overlap)[:3]}")
        merged.update(part)
    if set(merged) != set(locked):
        missing = set(locked) - set(merged)
        extra = set(merged) - set(locked)
        raise SystemExit(f"validation coverage mismatch: missing={len(missing)} extra={len(extra)}")
    for case in locked:
        expected = list(select_boundary_inner_indices(bank[case]))
        records = merged[case]
        if len(records) != 2 or [r.get("point_bank_index") for r in records] != expected:
            raise SystemExit(f"wrong two-prompt coverage: {case}")
        if any(r.get("validation_schema_version") != SCHEMA or
               r.get("checkpoint_signature") != signature["combined"]
               for r in records):
            raise SystemExit(f"schema/checkpoint mismatch: {case}")

    summaries = {state: _summarize_state(merged, state, args.bootstrap)
                 for state in ("state3", "state4", "state5")}
    # States 1--2 were validly computed before adaptation.  They are imported
    # as immutable diagnostic Dice baselines; model selection never uses them.
    if not args.frozen_results:
        raise SystemExit("explicit current frozen-validation shards are required")
    frozen_parts = {}
    for path in args.frozen_results:
        _require_file(path, "frozen validation result")
        part = json.load(open(path))
        overlap = set(frozen_parts) & set(part)
        if overlap:
            raise SystemExit(f"overlapping frozen result parts: {sorted(overlap)[:3]}")
        frozen_parts.update(part)
    if set(frozen_parts) != set(locked):
        raise SystemExit("frozen validation results do not cover locked val exactly")
    state2_merged = {}
    state1_merged = {modality: {} for modality in MODALITIES}
    for case in locked:
        rows = frozen_parts[case].get("records", [])
        expected_indices = list(select_boundary_inner_indices(bank[case]))
        expected_points = [bank[case]["points"][i] for i in expected_indices]
        if len(rows) != 2:
            raise SystemExit(f"frozen result does not have two prompts: {case}")
        for point_index, row, point in zip(expected_indices, rows, expected_points):
            if (int(row.get("point_bank_index", -1)) != point_index or
                    row.get("point_ijk") != [int(x) for x in point["ijk"]] or
                    row.get("point_type", row.get("type")) != point.get("type") or
                    int(row.get("frozen_schema_version", -1)) != 2):
                raise SystemExit(f"frozen prompt point identity mismatch: {case}")
            old_distance = row.get("dist_border")
            new_distance = point.get("dist_to_border_mm")
            if old_distance is None or new_distance is None or not np.isclose(
                    float(old_distance), float(new_distance), atol=1e-6):
                raise SystemExit(f"frozen prompt distance mismatch: {case}")
        state2_merged[case] = [{"state2": {"dice": float(row["dice_fusion"]),
                                               "failed": bool(row["fail_fusion"]),
                                               "hd95": None}}
                               for row in rows]
        for modality in MODALITIES:
            state1_merged[modality][case] = [
                {"state1": {"dice": float(row[f"dice_m_{modality}"]),
                             "failed": bool(row[f"fail_m_{modality}"]),
                             "hd95": None}} for row in rows]
    summaries["state2"] = _summarize_state(state2_merged, "state2", args.bootstrap)
    state1 = {modality: _summarize_state(state1_merged[modality], "state1",
                                         args.bootstrap)
              for modality in MODALITIES}

    # The locked rule selects only among states 3--5.
    selected = _select_state(summaries)
    selected_checkpoints = {"lora": {"path": os.path.abspath(args.lora_ckpt),
                                      "sha256": signature["lora"]}}
    if selected in ("state4", "state5"):
        name = "fusion_basic" if selected == "state4" else "fusion_full"
        path = args.fusion_basic_ckpt if selected == "state4" else args.fusion_full_ckpt
        selected_checkpoints[name] = {"path": os.path.abspath(path),
                                      "sha256": signature[name]}

    comparisons = {}
    for left, right in (("state3", "state2"), ("state4", "state3"),
                        ("state5", "state4")):
        comparisons[f"{left}_vs_{right}"] = M.paired_wilcoxon(
            summaries[left]["per_case_dice"], summaries[right]["per_case_dice"])
    summary = {"validation_schema_version": SCHEMA,
               "n_locked_cases": len(locked), "n_prompts_per_case": 2,
               "state1_by_modality": state1, "states": summaries,
               "paired_patient_wilcoxon": comparisons,
               "selection_candidates": ["state3", "state4", "state5"],
               "selection_rule": "max patient-mean Dice; exact tie: lower successful-run patient-mean HD95; then lower cost",
               "selected_state": selected}
    all_path = os.path.join(METRICS, f"{args.tag}_all_records.json")
    summary_path = os.path.join(METRICS, f"{args.tag}_summary.json")
    lock_path = os.path.join(METRICS, f"{args.tag}_selection_lock.json")
    records_hash = _json_sha256(merged)
    summary_hash = _json_sha256(summary)
    test_points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    _require_file(test_points_path, "test point bank")
    lock_body = {"selected_state": selected,
            "selected_validation_patient_mean_dice": summaries[selected]["patient_mean_dice"],
            "selected_validation_patient_mean_hd95_successful": summaries[selected]["patient_mean_hd95_successful"],
            "checkpoints": selected_checkpoints, "all_checkpoint_hashes": signature,
            "threshold": 0.5, "postprocess": "26-connected component containing prompt",
            "manifest_sha256": sha256(manifest_path),
            "points_sha256": sha256(points_path),
            "test_points_sha256": sha256(test_points_path),
            "frozen_result_sha256": {os.path.abspath(path): sha256(path)
                                      for path in args.frozen_results},
            "records_sha256": records_hash, "summary_sha256": summary_hash,
            "test_results_seen": False,
            "note": "This lock must be created before the first test-set inference."}
    if os.path.exists(lock_path):
        existing = json.load(open(lock_path))
        existing_body = dict(existing)
        existing_body.pop("locked_at_utc", None)
        if existing_body != lock_body:
            raise SystemExit(
                "selection lock already exists with different scientific content; "
                "use a new tag and document the change")
        lock = existing
    else:
        lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(),
                **lock_body}
    _atomic_json(all_path, merged)
    _atomic_json(summary_path, summary)
    if not os.path.exists(lock_path):
        _atomic_json(lock_path, lock)
    write_runtime_record(os.path.join(METRICS, f"{args.tag}_finalize_provenance.json"),
                         ROOT, args=args,
                         extra={"validation_schema_version": SCHEMA,
                                "selection_lock_sha256": sha256(lock_path)})
    print(f"[val] SELECTED {selected}; lock={lock_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--cases", help="unique locked-val subset JSON")
    parser.add_argument("--parts", nargs="+")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--lora-ckpt", required=True)
    parser.add_argument("--fusion-basic-ckpt", required=True)
    parser.add_argument("--fusion-full-ckpt", required=True)
    parser.add_argument("--frozen-results", nargs="+", default=None,
                        help="explicit schema-2 frozen shards generated for the current point bank")
    parser.add_argument("--lora-candidates",
                        default=os.path.join(CANDIDATES, "lora_val"))
    parser.add_argument("--stability-root",
                        default=os.path.join(CANDIDATES, "lora_val_stab"))
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    if args.finalize:
        finalize(args)
    else:
        if not args.device:
            parser.error("--device is required for evaluation")
        evaluate(args)


if __name__ == "__main__":
    main()

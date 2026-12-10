#!/usr/bin/env python3
"""Run locked test States 3--5 in one adapted-SAM pass per case.

External production driver: reference source remains unchanged.  It writes the
same per-state JSON schema expected by ``finalize_evaluation.py`` while sharing
the twelve central adapted candidates and the axial state for State-5 shifts.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import nibabel as nib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS
from sam21.core import load_video_predictor, postprocess, wt_and_component
from sam21.runner import CaseRunner, simple_fusion
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, learned_fusion,
                              load_fusion_checkpoint, memory_snapshot,
                              reset_peak_memory, sha256,
                              validate_locked_test_inputs)
from sam21 import metrics as M
from sam21.provenance import write_runtime_record
from shared_lora_evaluation import central_candidates_and_stability


def atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, ensure_ascii=False, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def require(path, label):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"missing {label}: {path}")


def check_ckpt(lock, key, path):
    actual = sha256(path)
    expected = lock.get("all_checkpoint_hashes", {}).get(key)
    if actual != expected:
        raise SystemExit(f"{key} checkpoint does not match selection lock")
    return actual


def state_label(state):
    return {
        "state3": "state3_adapted_simple",
        "state4": "state4_adapted_learned_basic",
        "state5": "state5_adapted_learned_full",
    }[state]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--lora-ckpt", required=True)
    ap.add_argument("--basic-ckpt", required=True)
    ap.add_argument("--full-ckpt", required=True)
    ap.add_argument("--selection-lock", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--tag-state3", required=True)
    ap.add_argument("--tag-state4", required=True)
    ap.add_argument("--tag-state5", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()
    for path, label in ((args.lora_ckpt, "LoRA checkpoint"),
                        (args.basic_ckpt, "Basic Fusion checkpoint"),
                        (args.full_ckpt, "Full Fusion checkpoint"),
                        (args.selection_lock, "selection lock"),
                        (args.cases, "test chunk")):
        require(path, label)

    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    bank = json.load(open(points_path, encoding="utf-8"))
    cases = json.load(open(args.cases, encoding="utf-8"))
    test_set = set(manifest["split"]["test"])
    if not cases or len(cases) != len(set(cases)) or not set(cases) <= test_set:
        raise SystemExit("invalid test chunk")
    lock = json.load(open(args.selection_lock, encoding="utf-8"))
    if lock.get("test_results_seen") is not False or lock.get("selected_state") != "state5":
        raise SystemExit("this shared driver requires pre-test State-5 selection")
    manifest_hash, points_hash = validate_locked_test_inputs(lock, manifest_path, points_path)
    lora_hash = check_ckpt(lock, "lora", args.lora_ckpt)
    basic_hash = check_ckpt(lock, "fusion_basic", args.basic_ckpt)
    full_hash = check_ckpt(lock, "fusion_full", args.full_ckpt)

    # Use the canonical signature payload, expressed locally to retain the
    # source function's exact hash contract without accepting arbitrary tags.
    from sam21.evaluation import evaluation_run_signature
    signatures = {
        "state3": evaluation_run_signature(args.selection_lock, "state3", manifest_hash, points_hash,
                                             lora_sha256=lora_hash),
        "state4": evaluation_run_signature(args.selection_lock, "state4", manifest_hash, points_hash,
                                             lora_sha256=lora_hash, fusion_sha256=basic_hash),
        "state5": evaluation_run_signature(args.selection_lock, "state5", manifest_hash, points_hash,
                                             lora_sha256=lora_hash, fusion_sha256=full_hash),
    }
    tags = {"state3": args.tag_state3, "state4": args.tag_state4, "state5": args.tag_state5}
    outputs = {state: os.path.join(METRICS, f"{tag}.json") for state, tag in tags.items()}
    existing = [path for path in outputs.values() if os.path.exists(path)]
    if existing:
        raise SystemExit("refusing to reuse shared-run outputs; choose fresh empty tags")
    results = {state: {} for state in tags}

    basic, basic_meta = load_fusion_checkpoint(args.basic_ckpt, args.device)
    full, full_meta = load_fusion_checkpoint(args.full_ckpt, args.device)
    if bool(basic.use_stability) or not bool(full.use_stability):
        raise SystemExit("fusion checkpoint stability modes are inconsistent")
    predictor = load_video_predictor(args.device, weights_path=args.lora_ckpt)
    checkpoints = {
        "lora": {"path": os.path.abspath(args.lora_ckpt), "sha256": lora_hash},
        "fusion_basic": {"path": os.path.abspath(args.basic_ckpt), "sha256": basic_hash,
                         "use_stability": False},
        "fusion_full": {"path": os.path.abspath(args.full_ckpt), "sha256": full_hash,
                        "use_stability": True},
    }
    for state, tag in tags.items():
        write_runtime_record(os.path.join(METRICS, f"{tag}_provenance.json"), ROOT, args=args,
                             extra={"evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                                    "shared_lora_execution": True,
                                    "shared_lora_contract": "central12_shared_state3_state4_state5; axial_embedding_shared_center_plus_6_perturbations",
                                    "checkpoints": checkpoints, "manifest_sha256": manifest_hash,
                                    "points_sha256": points_hash, "n_requested_cases": len(cases),
                                    "selection_lock_path": os.path.abspath(args.selection_lock),
                                    "selection_lock_sha256": sha256(args.selection_lock),
                                    "locked_method_state": state})

    adapter = None
    if os.environ.get("SAM_BTS_CENTER_FAILED_HOTFIX") == "1":
        from runtime_adapter import apply_center_failed_v1
        adapter = apply_center_failed_v1
    t_all = time.time()
    for index, case in enumerate(cases):
        seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
        seg = seg_nii.get_fdata().astype(np.uint8)
        item = bank[case]; point_index = int(item["main_point_idx"])
        point_info = item["points"][point_index]
        ijk = tuple(int(x) for x in point_info["ijk"])
        gt = wt_and_component(seg, ijk)
        if gt is None:
            raise RuntimeError(f"locked point outside WT: {case} {ijk}")
        sampling = tuple(float(x) for x in seg_nii.header.get_zooms()[:3])
        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
        load_t = time.perf_counter(); runner.load(); load_seconds = time.perf_counter() - load_t
        reset_peak_memory(args.device)
        t0 = time.perf_counter()
        try:
            candidates, qualities, stability, stability_diag = central_candidates_and_stability(
                runner, ijk, seg_nii.affine)
            if adapter is not None:
                repaired, diagnostics, changed = adapter([stability], [stability_diag])
                stability, stability_diag = repaired[0], diagnostics[0]
            p3 = simple_fusion(candidates)
            p4, _ = learned_fusion(basic, candidates, qualities, ijk, seg_nii,
                                   stability=None, device=args.device)
            p5, _ = learned_fusion(full, candidates, qualities, ijk, seg_nii,
                                   stability=stability, device=args.device)
        finally:
            runner.release()
        elapsed = time.perf_counter() - t0
        mem = memory_snapshot(args.device)
        for state, probability in (("state3", p3), ("state4", p4), ("state5", p5)):
            mask, failed = postprocess(probability, ijk)
            fm = M.full_metrics(mask, gt, failed=bool(failed), sampling=sampling)
            record = {"evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                      "run_signature": signatures[state],
                      # Central inference is physically shared.  This time is
                      # pipeline time, not an independent per-state timing claim.
                      "seconds": float(elapsed), "shared_execution_seconds": float(elapsed),
                      "case_load_seconds": float(load_seconds), "point_ijk": list(ijk),
                      "point_bank_index": point_index, "point_type": point_info["type"],
                      "subregion": point_info["subregion"], **mem, **fm}
            if state == "state5":
                record["stability_failure_rate"] = stability_diag["overall_failure_rate"]
                record["stability_failure_by_modality"] = {
                    m: data["failure_rate"] for m, data in stability_diag["modalities"].items()}
                record["center_failed_runtime_hotfix_count"] = int(
                    sum(bool(data.get("center_failed_hotfix_applied", False))
                        for data in stability_diag["modalities"].values()))
            results[state][case] = record
            atomic(outputs[state], results[state])
        print(f"[shared-test] {index+1}/{len(cases)} {case}: "
              f"s3={results['state3'][case]['dice']:.4f} "
              f"s4={results['state4'][case]['dice']:.4f} "
              f"s5={results['state5'][case]['dice']:.4f} ({elapsed:.0f}s)", flush=True)

    for state, tag in tags.items():
        summary = M.aggregate_records(results[state], n_boot=args.bootstrap)
        summary.update({"state": "lora" if state == "state3" else "fusion",
                        "method_state": state_label(state), "tag": tag,
                        "elapsed_total_seconds": time.time() - t_all,
                        "fusion_use_stability": None if state == "state3" else state == "state5",
                        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                        "run_signature": signatures[state], "checkpoints": checkpoints,
                        "shared_lora_execution": True,
                        "timing_note": "central candidates and State-5 axial shifts were shared; per-record seconds are shared pipeline time"})
        atomic(os.path.join(METRICS, f"{tag}_summary.json"), summary)
    print("SHARED LORA TEST SHARD PASS", flush=True)

if __name__ == "__main__":
    main()

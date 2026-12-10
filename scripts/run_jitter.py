#!/usr/bin/env python3
"""Independent public ±2 mm prompt-jitter evaluation after method selection.

For every locked main test prompt, this driver reruns the *entire selected
method* at the central point and at the six physical ±2 mm offsets.  Inference
receives only MRI, prompt, and frozen selected checkpoints.  Segmentation GT is
loaded only after inference to score central/shifted outputs and to record the
post-hoc diagnostic that a shifted point left the ORIGINAL central GT target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS, MODALITIES
from sam21 import metrics as M
from sam21.core import load_video_predictor, postprocess, wt_and_component
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, evaluation_run_signature,
                              learned_fusion, load_fusion_checkpoint,
                              memory_snapshot, reset_peak_memory, sha256,
                              validate_locked_test_inputs,
                              validate_selection_lock)
from sam21.jitter import (JITTER_SCHEMA_VERSION, named_offsets_mm, mask_dice,
                          point_in_original_target)
from sam21.provenance import write_runtime_record
from sam21.runner import CaseRunner, simple_fusion
from sam21.stability import realized_perturbation


def _require(path, label):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"خطا: {label} معتبر لازم است: {path}")


def _atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, ensure_ascii=False, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def _jitter_signature(base_signature: str) -> str:
    payload = {"base_evaluation_signature": base_signature,
               "jitter_schema_version": JITTER_SCHEMA_VERSION,
               "protocol": "selected-method-full-rerun-central-plus-six-physical-2mm"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _infer(runner, state, fusion_net, point, ref_nii, device):
    """Inference-only helper.  No GT object is accepted or read here."""
    if state == "fusion":
        cands, qualities = runner.run_prompt(point, return_quality=True)
        prob, diag = learned_fusion(fusion_net, cands, qualities, point, ref_nii,
                                    runner=runner, device=device)
    else:
        cands = runner.run_prompt(point, return_quality=False)
        prob, diag = simple_fusion(cands), None
    mask, failed = postprocess(prob, point)
    return mask, bool(failed), diag


def _pred_volume_ml(mask, failed, voxel_ml):
    return 0.0 if failed or mask is None else float(np.asarray(mask, bool).sum()) * voxel_ml


def _perturbation_point(perturbation: dict) -> tuple[int, int, int]:
    """Convert realized-perturbation metadata to the only prompt type accepted by SAM."""
    point = perturbation.get("ijk") if isinstance(perturbation, dict) else None
    if not isinstance(point, (tuple, list, np.ndarray)) or len(point) != 3:
        raise ValueError("realized perturbation must carry a 3-D ijk coordinate")
    return tuple(int(x) for x in point)


def _validate_existing(results, cases, signature):
    if not isinstance(results, dict):
        raise SystemExit("jitter output root must be a mapping")
    extras = sorted(set(results) - set(cases))
    if extras:
        raise SystemExit(f"jitter tag contains cases outside this shard: {len(extras)}")
    for case, rec in results.items():
        if rec.get("jitter_schema_version") != JITTER_SCHEMA_VERSION or \
                rec.get("run_signature") != signature:
            raise SystemExit(f"jitter tag has an incompatible existing record: {case}")
        shifts = rec.get("shifts")
        if not isinstance(shifts, list) or len(shifts) != 6:
            raise SystemExit(f"jitter tag has incomplete existing record: {case}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--state", choices=["lora", "fusion"], required=True)
    parser.add_argument("--lora-ckpt", required=True)
    parser.add_argument("--fusion-ckpt")
    parser.add_argument("--selection-lock", required=True)
    parser.add_argument("--cases", help="JSON shard; must be a test subset")
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    _require(args.lora_ckpt, "--lora-ckpt")
    if args.state == "fusion": _require(args.fusion_ckpt, "--fusion-ckpt")

    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    with open(manifest_path, encoding="utf-8") as handle: manifest = json.load(handle)
    with open(points_path, encoding="utf-8") as handle: bank = json.load(handle)
    all_cases = list(manifest["split"]["test"])
    cases = json.load(open(args.cases, encoding="utf-8")) if args.cases else all_cases
    if not cases or len(cases) != len(set(cases)) or set(cases) - set(all_cases):
        raise SystemExit("jitter cases must be a nonempty, unique test subset")

    fusion_net = None
    if args.state == "fusion":
        fusion_net, _ = load_fusion_checkpoint(args.fusion_ckpt, args.device)
    lock, method_state = validate_selection_lock(
        args.selection_lock, args.state, lora_ckpt=args.lora_ckpt,
        fusion_ckpt=args.fusion_ckpt,
        use_stability=(bool(fusion_net.use_stability) if fusion_net else None))
    manifest_hash, points_hash = validate_locked_test_inputs(lock, manifest_path, points_path)
    base_signature = evaluation_run_signature(
        args.selection_lock, method_state, manifest_hash, points_hash,
        lora_sha256=sha256(args.lora_ckpt),
        fusion_sha256=(sha256(args.fusion_ckpt) if args.fusion_ckpt else None))
    signature = _jitter_signature(base_signature)

    out_path = os.path.join(METRICS, f"{args.tag}.json")
    results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    _validate_existing(results, cases, signature)

    checkpoints = {"lora": {"path": os.path.abspath(args.lora_ckpt),
                              "sha256": sha256(args.lora_ckpt)}}
    if args.fusion_ckpt:
        checkpoints["fusion"] = {"path": os.path.abspath(args.fusion_ckpt),
                                  "sha256": sha256(args.fusion_ckpt),
                                  "use_stability": bool(fusion_net.use_stability)}
    write_runtime_record(
        os.path.join(METRICS, f"{args.tag}_provenance.json"), ROOT, args=args,
        extra={"jitter_schema_version": JITTER_SCHEMA_VERSION,
               "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
               "run_signature": signature, "base_evaluation_signature": base_signature,
               "protocol": "central-plus-six-physical-2mm-selected-method-reruns",
               "inference_uses_ground_truth": False, "checkpoints": checkpoints,
               "manifest_sha256": manifest_hash, "points_sha256": points_hash,
               "selection_lock_sha256": sha256(args.selection_lock),
               "locked_method_state": method_state, "n_requested_cases": len(cases)})

    predictor = load_video_predictor(args.device, weights_path=args.lora_ckpt)
    offsets = named_offsets_mm()
    for ordinal, case in enumerate(cases, 1):
        if case in results:
            continue
        # Only an MRI reference is available during inference.  The segmentation
        # file is loaded after runner.release(), exclusively for scoring.
        ref_nii = nib.load(os.path.join(BRATS_ROOT, case,
                                        f"{case}_{MODALITIES[0]}.nii.gz"))
        shape = tuple(int(x) for x in ref_nii.shape[:3])
        point_index = int(bank[case]["main_point_idx"])
        central_point = tuple(int(x) for x in bank[case]["points"][point_index]["ijk"])
        shifted = [(label, delta, realized_perturbation(central_point, ref_nii.affine, delta, shape))
                   for label, delta in offsets]

        # Strict inference phase: GT segmentation data is intentionally not read.
        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
        load_started = time.perf_counter(); runner.load()
        load_seconds = time.perf_counter() - load_started
        reset_peak_memory(args.device)
        try:
            started = time.perf_counter()
            central_mask, central_failed, central_diag = _infer(
                runner, args.state, fusion_net, central_point, ref_nii, args.device)
            central_seconds = time.perf_counter() - started
            shifted_outputs = []
            for label, delta, perturbation in shifted:
                shifted_point = _perturbation_point(perturbation)
                started = time.perf_counter()
                mask, failed, diag = _infer(
                    runner, args.state, fusion_net, shifted_point, ref_nii, args.device)
                shifted_outputs.append((label, delta, perturbation, mask, failed, diag,
                                        time.perf_counter() - started))
        finally:
            runner.release()
        mem = memory_snapshot(args.device)

        # Post-inference evaluation phase only: GT defines central target and diagnostics.
        seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
        seg = seg_nii.get_fdata().astype(np.uint8)
        sampling = tuple(float(x) for x in seg_nii.header.get_zooms()[:3])
        voxel_ml = float(np.prod(np.asarray(sampling))) / 1000.0
        original_target = wt_and_component(seg, central_point)
        if original_target is None:
            raise RuntimeError(f"locked central test point outside WT: {case}")
        central_metrics = M.full_metrics(central_mask, original_target, central_failed,
                                         sampling=sampling)
        central_volume = _pred_volume_ml(central_mask, central_failed, voxel_ml)
        rows = []
        for label, delta, perturbation, mask, failed, diag, seconds in shifted_outputs:
            shifted_point = tuple(perturbation["ijk"])
            metrics = M.full_metrics(mask, original_target, failed, sampling=sampling)
            volume = _pred_volume_ml(mask, failed, voxel_ml)
            row = {
                "label": label, "world_offset_mm": list(delta),
                "point_ijk": list(shifted_point),
                "requested_offset_mm": list(perturbation["requested_mm"]),
                "realized_offset_mm": list(perturbation["realized_mm"]),
                "perturbation_clipped": bool(perturbation["clipped"]),
                "point_collapsed_to_central": bool(shifted_point == central_point),
                "shifted_point_outside_original_target": bool(
                    not point_in_original_target(original_target, shifted_point)),
                "seconds": float(seconds), "pred_volume_ml": volume,
                "volume_delta_ml_vs_central": float(volume - central_volume),
                "volume_rel_change_vs_central": float(
                    (volume - central_volume) / max(central_volume, voxel_ml)),
                "mask_dice_vs_central": mask_dice(central_mask, mask, central_failed, failed),
                "dice_delta_vs_central": float(metrics["dice"] - central_metrics["dice"]),
                **metrics,
            }
            if diag is not None:
                row["internal_stability_failure_rate"] = diag["overall_failure_rate"]
            rows.append(row)
        result = {
            "jitter_schema_version": JITTER_SCHEMA_VERSION,
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "run_signature": signature, "base_evaluation_signature": base_signature,
            "case_load_seconds": float(load_seconds), "point_bank_index": point_index,
            "central_point_ijk": list(central_point),
            "central": {"seconds": float(central_seconds), "pred_volume_ml": central_volume,
                        **central_metrics}, "shifts": rows, **mem,
        }
        if central_diag is not None:
            result["central"]["internal_stability_failure_rate"] = central_diag["overall_failure_rate"]
        results[case] = result
        _atomic(out_path, results)
        print(f"[jitter] {ordinal}/{len(cases)} {case}: central Dice="
              f"{central_metrics['dice']:.4f}, shifted failures="
              f"{sum(bool(r['failed']) for r in rows)}/6", flush=True)
    print(f"[jitter] DONE: {len(results)}/{len(cases)} cases", flush=True)


if __name__ == "__main__":
    main()

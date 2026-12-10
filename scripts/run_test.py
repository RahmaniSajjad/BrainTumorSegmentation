# ارزیابی اصلی test (§۱۲): یک نقطه‌ی ثابت برای هر یک از ۲۵۰ بیمار.
# failure در تحلیل اصلی Dice=0 می‌گیرد. وضعیت fusion همواره به هر دو checkpoint
# سازگارسازی و تلفیق نیاز دارد؛ checkpoint کامل ویژگی‌های پایداری را نیز اجرا می‌کند.
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS, PREDICTIONS
from sam21.core import load_video_predictor, postprocess, wt_and_component
from sam21.runner import CaseRunner, simple_fusion
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, evaluation_run_signature,
                              learned_fusion, load_fusion_checkpoint,
                              memory_snapshot, reset_peak_memory, sha256,
                              validate_locked_test_inputs,
                              validate_selection_lock)
from sam21 import metrics as M
from sam21.provenance import write_runtime_record


def _require(path, label):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"خطا: {label} معتبر لازم است: {path}")


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--state", choices=["frozen", "lora", "fusion"], default="lora")
    ap.add_argument("--lora-ckpt")
    ap.add_argument("--fusion-ckpt")
    ap.add_argument("--selection-lock", required=True,
                    help="pre-test validation selection lock")
    ap.add_argument("--allow-nonselected", action="store_true",
                    help="explicit secondary ablation; never use for primary test")
    ap.add_argument("--cases", help="فایل JSON چانک‌شده؛ باید زیرمجموعه test باشد")
    ap.add_argument("--tag")
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--compare-with", help="JSON نتیجه وضعیت مرجع برای Wilcoxon جفت‌شده")
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()

    if a.state in ("lora", "fusion"):
        _require(a.lora_ckpt, "--lora-ckpt")
    if a.state == "fusion":
        _require(a.fusion_ckpt, "--fusion-ckpt")

    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    manifest = json.load(open(manifest_path))
    test_set = set(manifest["split"]["test"])
    cases = json.load(open(a.cases)) if a.cases else list(manifest["split"]["test"])
    if len(cases) != len(set(cases)):
        raise SystemExit("خطا: فهرست کیس آزمون تکراری است")
    unknown = sorted(set(cases) - test_set)
    if unknown:
        raise SystemExit(f"خطا: {len(unknown)} کیس ورودی خارج از split آزمون است")
    bank = json.load(open(points_path))
    tag = a.tag or f"test_{a.state}"
    out_path = os.path.join(METRICS, f"{tag}.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    # Signature validation is completed after the selection lock is loaded.
    stale = [case for case, rec in results.items()
             if rec.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION]
    if stale:
        raise SystemExit(
            f"خطا: خروجی tag={tag} شامل {len(stale)} رکورد قدیمی/ناسازگار است؛ "
            "برای اجرای سالم tag تازه انتخاب کنید")
    extras = sorted(set(results) - set(cases))
    if extras:
        raise SystemExit(f"tag={tag} contains cases outside this shard: {len(extras)}")
    if results:
        print(f"[test] ازسرگیری: {len(results)} نتیجه موجود", flush=True)

    fusion_net = None
    fusion_meta = None
    if a.state == "fusion":
        fusion_net, fusion_meta = load_fusion_checkpoint(a.fusion_ckpt, a.device)
        print(f"[test] learned fusion; use_stability={fusion_net.use_stability}", flush=True)

    selection_lock, locked_method_state = validate_selection_lock(
        a.selection_lock, a.state, lora_ckpt=a.lora_ckpt,
        fusion_ckpt=a.fusion_ckpt,
        use_stability=(bool(fusion_net.use_stability) if fusion_net else None),
        allow_nonselected=a.allow_nonselected)
    manifest_hash, points_hash = validate_locked_test_inputs(
        selection_lock, manifest_path, points_path)
    lora_hash = sha256(a.lora_ckpt) if a.lora_ckpt else None
    fusion_hash = sha256(a.fusion_ckpt) if a.fusion_ckpt else None
    run_signature = evaluation_run_signature(
        a.selection_lock, locked_method_state, manifest_hash, points_hash,
        lora_sha256=lora_hash, fusion_sha256=fusion_hash)
    mismatched = [case for case, rec in results.items()
                  if rec.get("run_signature") != run_signature]
    if mismatched:
        raise SystemExit(f"tag={tag} belongs to another locked run: {len(mismatched)} records")

    predictor = load_video_predictor(
        a.device, weights_path=(a.lora_ckpt if a.state != "frozen" else None))

    checkpoints = {}
    if a.lora_ckpt:
        checkpoints["lora"] = {"path": os.path.abspath(a.lora_ckpt),
                               "sha256": sha256(a.lora_ckpt)}
    if a.fusion_ckpt:
        checkpoints["fusion"] = {"path": os.path.abspath(a.fusion_ckpt),
                                  "sha256": sha256(a.fusion_ckpt),
                                  "use_stability": bool(fusion_net.use_stability)}
    write_runtime_record(
        os.path.join(METRICS, f"{tag}_provenance.json"), ROOT, args=a,
        extra={"evaluation_schema_version": EVALUATION_SCHEMA_VERSION, "checkpoints": checkpoints,
               "manifest_sha256": manifest_hash,
               "points_sha256": points_hash,
               "n_requested_cases": len(cases),
               "selection_lock_path": os.path.abspath(a.selection_lock),
               "selection_lock_sha256": sha256(a.selection_lock),
               "locked_method_state": locked_method_state})

    t_all = time.time()
    for ci, case in enumerate(cases):
        if case in results and "dice" in results[case]:
            continue
        seg_path = os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz")
        seg_nii = nib.load(seg_path)
        seg = seg_nii.get_fdata().astype(np.uint8)
        rec_bank = bank[case]
        mi = rec_bank.get("main_point_idx")
        if mi is None:
            raise RuntimeError(f"main_point_idx missing for {case}")
        p = rec_bank["points"][int(mi)]
        ijk = tuple(int(x) for x in p["ijk"])
        gt = wt_and_component(seg, ijk)
        if gt is None:
            raise RuntimeError(f"locked test point lies outside WT: {case} {ijk}")
        sampling = tuple(float(x) for x in seg_nii.header.get_zooms()[:3])

        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
        load_started = time.perf_counter()
        runner.load()
        case_load_seconds = time.perf_counter() - load_started
        reset_peak_memory(a.device)
        t0 = time.perf_counter()
        try:
            if a.state == "fusion":
                cands, qualities = runner.run_prompt(ijk, return_quality=True)
                prob, stab_diag = learned_fusion(
                    fusion_net, cands, qualities, ijk, seg_nii,
                    runner=runner, device=a.device)
            else:
                cands = runner.run_prompt(ijk)
                prob, stab_diag = simple_fusion(cands), None
        finally:
            runner.release()
        elapsed = time.perf_counter() - t0
        mem = memory_snapshot(a.device)
        mask, fail = postprocess(prob, ijk)
        failed = bool(fail)
        fm = M.full_metrics(mask, gt, failed=failed, sampling=sampling)
        rec = {"evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
               "run_signature": run_signature,
               "seconds": float(elapsed),
               "case_load_seconds": float(case_load_seconds),
               "point_ijk": list(ijk), "point_bank_index": int(mi),
               "point_type": p["type"], "subregion": p["subregion"], **mem, **fm}
        if a.state == "frozen":
            # State 1 of the locked ladder is obtained from the same twelve
            # frozen candidates, without any extra propagation.
            rec["state1_modality_three_view"] = {}
            rec["state1_modality_view"] = {}
            for modality, by_view in cands.items():
                p_mod = np.mean([by_view[v] for v in by_view], axis=0)
                m_mod, f_mod = postprocess(p_mod, ijk)
                rec["state1_modality_three_view"][modality] = M.full_metrics(
                    m_mod, gt, bool(f_mod), sampling=sampling)
                rec["state1_modality_view"][modality] = {}
                for view, p_view in by_view.items():
                    m_view, f_view = postprocess(p_view, ijk)
                    rec["state1_modality_view"][modality][view] = {
                        "dice": M.full_metrics(m_view, gt, bool(f_view),
                                               sampling=sampling)["dice"],
                        "failed": bool(f_view)}
        if stab_diag is not None:
            rec["stability_failure_rate"] = stab_diag["overall_failure_rate"]
            rec["stability_failure_by_modality"] = {
                m: x["failure_rate"] for m, x in stab_diag["modalities"].items()}
        results[case] = rec
        if a.save_masks:
            d = os.path.join(PREDICTIONS, tag); os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"{case}.npy"),
                    (np.zeros_like(seg, dtype=np.uint8) if mask is None
                     else mask.astype(np.uint8)))
        _write_json(out_path, results)
        print(f"[test] {ci+1}/{len(cases)} {case}: dice={fm['dice']:.4f} "
              f"fail={fm['failed']} ({elapsed:.0f}s)", flush=True)

    summary = M.aggregate_records(results, n_boot=a.bootstrap)
    method_state = ({"frozen": "state2_frozen_simple",
                     "lora": "state3_adapted_simple"}.get(a.state)
                    or ("state5_adapted_learned_full" if fusion_net.use_stability
                        else "state4_adapted_learned_basic"))
    summary.update({"state": a.state, "method_state": method_state, "tag": tag,
                    "elapsed_total_seconds": time.time()-t_all,
                    "fusion_use_stability": (bool(fusion_net.use_stability)
                                             if fusion_net is not None else None),
                    "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                    "run_signature": run_signature, "checkpoints": checkpoints})
    if a.state == "frozen":
        summary["state1_frozen_independent_modalities"] = {
            modality: M.aggregate_records(
                {case: rec["state1_modality_three_view"][modality]
                 for case, rec in results.items()}, n_boot=a.bootstrap)
            for modality in next(iter(results.values()))[
                "state1_modality_three_view"]} if results else {}
    if a.compare_with:
        ref = json.load(open(a.compare_with))
        ref_dice = {c: float(r["dice"]) for c, r in ref.items() if "dice" in r}
        summary["paired_wilcoxon_vs"] = {
            "path": os.path.abspath(a.compare_with),
            **M.paired_wilcoxon(summary["per_case_dice"], ref_dice)}
    _write_json(os.path.join(METRICS, f"{tag}_summary.json"), summary)
    d = summary["primary_dice_including_failures"]
    print(f"[test] DONE {d['mean']:.4f} ± {d['std']:.4f}; "
          f"fail={summary['failure_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()

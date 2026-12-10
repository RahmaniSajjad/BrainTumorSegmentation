# تحلیل چندنقطه‌ای §۱۲: ۵۰ کیس ازپیش‌قفل‌شده × ۱۰ نقطه.
# واحد تحلیل بیمار است و failureها با Dice=0 در تحلیل اصلی باقی می‌مانند.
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
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS
from sam21.core import load_video_predictor, postprocess, wt_and_component
from sam21.runner import CaseRunner, simple_fusion
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, evaluation_run_signature,
                              learned_fusion, load_fusion_checkpoint,
                              make_stability_many, memory_snapshot,
                              reset_peak_memory, sha256,
                              validate_locked_test_inputs,
                              validate_selection_lock)
from sam21 import metrics as M
from sam21.provenance import write_runtime_record


def _require(path, label):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"خطا: {label} معتبر لازم است: {path}")


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _desc(records, key="dice"):
    a = np.asarray([r[key] for r in records if r.get(key) is not None], float)
    if not len(a): return None
    return {"n": int(len(a)), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a)>1 else 0.0,
            "median": float(np.median(a)),
            "iqr": [float(np.percentile(a,25)), float(np.percentile(a,75))],
            "range": [float(a.min()), float(a.max())]}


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
    ap.add_argument("--cases", help="چانک اختیاری؛ باید زیرمجموعه multiprompt_test باشد")
    ap.add_argument("--n-points", type=int, default=10)
    ap.add_argument("--tag")
    ap.add_argument("--compare-with", help="خروجی چندنقطه‌ای مرجع برای Wilcoxon بیمارمحور")
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()
    if a.state in ("lora", "fusion"): _require(a.lora_ckpt, "--lora-ckpt")
    if a.state == "fusion": _require(a.fusion_ckpt, "--fusion-ckpt")

    manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
    points_path = os.path.join(MANIFEST_DIR, "points_test.json")
    manifest = json.load(open(manifest_path))
    locked = list(manifest["multiprompt_test"])
    cases = json.load(open(a.cases)) if a.cases else locked
    if not cases or len(cases) != len(set(cases)):
        raise SystemExit("خطا: فهرست حساسیت باید ناتهی و بدون تکرار باشد")
    if set(cases) - set(locked):
        raise SystemExit("خطا: چانک شامل کیس خارج از multiprompt_test قفل‌شده است")
    bank = json.load(open(points_path))
    if a.n_points != 10:
        raise SystemExit("خطا: پروتکل قفل‌شده حساسیت دقیقاً ۱۰ نقطه دارد")
    tag = a.tag or f"sens_{a.state}"
    out_path = os.path.join(METRICS, f"{tag}.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    stale = [(case, i) for case, recs in results.items()
             for i, rec in enumerate(recs)
             if rec.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION]
    if stale:
        raise SystemExit(
            f"خطا: خروجی tag={tag} شامل {len(stale)} رکورد قدیمی/ناسازگار است؛ "
            "برای اجرای سالم tag تازه انتخاب کنید")
    extras = sorted(set(results) - set(cases))
    if extras:
        raise SystemExit(f"tag={tag} contains cases outside this shard: {len(extras)}")

    fusion_net = None
    if a.state == "fusion":
        fusion_net, _ = load_fusion_checkpoint(a.fusion_ckpt, a.device)
        print(f"[sens] learned fusion; use_stability={fusion_net.use_stability}", flush=True)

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
    mismatched = [(case, index) for case, records in results.items()
                  for index, record in enumerate(records)
                  if record.get("run_signature") != run_signature]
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
               "locked_multiprompt_cases": locked,
               "n_requested_cases": len(cases),
               "selection_lock_path": os.path.abspath(a.selection_lock),
               "selection_lock_sha256": sha256(a.selection_lock),
               "locked_method_state": locked_method_state})

    for ci, case in enumerate(cases):
        seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
        seg = seg_nii.get_fdata().astype(np.uint8)
        sampling = tuple(float(x) for x in seg_nii.header.get_zooms()[:3])
        pts = bank[case]["points"][:a.n_points]
        recs = results.setdefault(case, [])
        if len(recs) > len(pts):
            raise RuntimeError(f"خروجی موجود {case} بیش از تعداد نقاط است")
        if [record.get("point_index") for record in recs] != list(range(len(recs))):
            raise RuntimeError(f"خروجی موجود {case} ترتیب نقطه ناسازگار دارد")
        remaining = list(range(len(recs), len(pts)))
        if not remaining:
            continue
        points = [tuple(int(x) for x in pts[pi]["ijk"]) for pi in remaining]
        ground_truths = []
        for pi, point in zip(remaining, points):
            gt = wt_and_component(seg, point)
            if gt is None:
                raise RuntimeError(
                    f"locked sensitivity point lies outside WT: {case} p{pi}")
            ground_truths.append(gt)

        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
        load_started = time.perf_counter()
        runner.load()
        case_load_seconds = time.perf_counter() - load_started
        reset_peak_memory(a.device)
        batch_started = time.perf_counter()
        try:
            if a.state == "fusion":
                cands_list, qualities_list = runner.run_prompts(
                    points, return_quality=True)
            else:
                cands_list = runner.run_prompts(points, return_quality=False)
                qualities_list = [None] * len(points)
            central_seconds = time.perf_counter() - batch_started

            stability_list = [None] * len(points)
            stability_diag = [None] * len(points)
            stability_seconds = 0.0
            if a.state == "fusion" and bool(fusion_net.use_stability):
                stability_started = time.perf_counter()
                stability_list, stability_diag = make_stability_many(
                    runner, cands_list, points, seg_nii.affine)
                stability_seconds = time.perf_counter() - stability_started

            new_records = []
            shared_seconds = ((central_seconds + stability_seconds)
                              / len(points))
            for local_index, (pi, point, gt, cands, qualities, stability) in enumerate(
                    zip(remaining, points, ground_truths, cands_list,
                        qualities_list, stability_list)):
                fusion_started = time.perf_counter()
                if a.state == "fusion":
                    prob, _ = learned_fusion(
                        fusion_net, cands, qualities, point, seg_nii,
                        device=a.device, stability=stability)
                else:
                    prob = simple_fusion(cands)
                fusion_seconds = time.perf_counter() - fusion_started
                mask, fail = postprocess(prob, point)
                fm = M.full_metrics(mask, gt, bool(fail), sampling=sampling)
                p = pts[pi]
                rec = {"evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                       "run_signature": run_signature,
                       "point_index": pi, "ijk": list(point), "type": p["type"],
                       "subregion": p["subregion"],
                       "dist_to_border_mm": float(p["dist_to_border_mm"]),
                       "seconds": float(shared_seconds + fusion_seconds),
                       "central_batch_seconds": float(central_seconds),
                       "stability_batch_seconds": float(stability_seconds),
                       "fusion_only_seconds": float(fusion_seconds),
                       "batch_size": len(points),
                       "case_load_seconds": (float(case_load_seconds)
                                             if local_index == 0 else 0.0),
                       **fm}
                diag = stability_diag[local_index]
                if diag is not None:
                    rec["stability_failure_rate"] = diag["overall_failure_rate"]
                    rec["stability_failure_by_modality"] = {
                        m: x["failure_rate"]
                        for m, x in diag["modalities"].items()}
                new_records.append(rec)
        finally:
            runner.release()
        mem = memory_snapshot(a.device)
        for rec in new_records:
            rec.update(mem)
            recs.append(rec)
        _write(out_path, results)
        print(f"[sens] {ci+1}/{len(cases)} {case}: {len(new_records)} prompts; "
              f"mean dice={np.mean([r['dice'] for r in new_records]):.4f}",
              flush=True)

    complete = {c:r for c,r in results.items() if len(r) == a.n_points}
    dices = {c: [float(x["dice"]) for x in recs] for c,recs in complete.items()}
    sa = M.sensitivity_analysis(dices)
    flat = [r for recs in complete.values() for r in recs]
    successful = [r for r in flat if not r["failed"]]
    by_type = {k: _desc([r for r in flat if r["type"] == k])
               for k in sorted({r["type"] for r in flat})}
    by_sub = {k: _desc([r for r in flat if r["subregion"] == k])
              for k in sorted({r["subregion"] for r in flat})}
    per_case = {}
    for c,recs in complete.items():
        vals = np.asarray([r["dice"] for r in recs], float)
        per_case[c] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
                       "median": float(np.median(vals)),
                       "iqr": [float(np.percentile(vals,25)), float(np.percentile(vals,75))],
                       "range": [float(vals.min()), float(vals.max())],
                       "worst": float(vals.min()),
                       "failure_rate": float(np.mean([r["failed"] for r in recs]))}
    means = np.asarray([x["mean"] for x in per_case.values()], float)
    ci = M.bootstrap_ci(means, n_boot=a.bootstrap) if len(means) else None
    reported_metrics = ("dice", "iou", "sensitivity", "precision",
                        "volume_rel_err", "pred_volume_ml", "gt_volume_ml",
                        "hd95", "nsd", "drift_outside_extent_frac",
                        "drift_max_mm", "seconds",
                        "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes")
    analysis = {
        "state": a.state, "tag": tag,
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "run_signature": run_signature,
        "checkpoints": checkpoints, "locked_cases": locked,
        "n_complete_cases": len(complete), "n_prompts": len(flat),
        "fusion_use_stability": (bool(fusion_net.use_stability) if fusion_net else None),
        "sensitivity_including_failures": sa,
        "patient_mean_bootstrap_ci95": ([ci["ci95_lo"],ci["ci95_hi"]] if ci else None),
        "per_case": per_case, "by_point_type": by_type, "by_subregion": by_sub,
        "distance_to_border_mm": _desc(flat, "dist_to_border_mm"),
        "failure_rate": float(np.mean([r["failed"] for r in flat])) if flat else None,
        "all_prompts_metrics": {k: _desc(flat, k) for k in reported_metrics},
        "successful_only_sensitivity": {
            "n": len(successful),
            "metrics": {k: _desc(successful, k) for k in reported_metrics},
            "by_point_type": {
                k: _desc([r for r in successful if r["type"] == k])
                for k in by_type}},
        "runtime_seconds_per_prompt": _desc(flat, "seconds"),
        "case_load_seconds_total": float(sum(
            r.get("case_load_seconds", 0.0) for r in flat)),
        "gpu_peak_allocated_bytes": _desc(flat, "gpu_peak_allocated_bytes"),
        "gpu_peak_reserved_bytes": _desc(flat, "gpu_peak_reserved_bytes"),
    }
    if a.compare_with:
        ref = json.load(open(a.compare_with))
        ref_case = {c: float(np.mean([r["dice"] for r in recs]))
                    for c,recs in ref.items() if len(recs) == a.n_points}
        analysis["paired_wilcoxon_vs"] = {"path": os.path.abspath(a.compare_with),
                                           **M.paired_wilcoxon(
                                               {c:x["mean"] for c,x in per_case.items()},
                                               ref_case)}
    _write(os.path.join(METRICS, f"{tag}_analysis.json"), analysis)
    print(f"[sens] DONE: n={len(complete)}, mean={sa['mean_of_case_means']:.4f}, "
          f"within_share={sa['var_within_share']:.4f}", flush=True)


if __name__ == "__main__":
    main()

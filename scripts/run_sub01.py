# ارزیابی تکمیلی sub-01 (§۱۳): بازوی frozen مرکزی، روش کامل در ۱۳ موقعیت،
# آمار توصیفی پایداری و دو خروجی کور با ترتیب seed=42.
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
from paths import MANIFEST_DIR, MODALITIES, VIEWS, RUNS
from sam21.core import load_video_predictor, postprocess
from sam21.runner import CaseRunner, simple_fusion
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, learned_fusion,
                              load_fusion_checkpoint, make_stability_many,
                              memory_snapshot, reset_peak_memory, sha256,
                              validate_locked_test_inputs,
                              validate_selection_lock)
from sam21.stability import operational_failure, realized_perturbation
from sam21.provenance import write_runtime_record

PRIVATE_ROOT = os.environ.get("BTS_PRIVATE_ROOT", os.path.join(ROOT, "private_data"))
PREPROC = os.environ.get("BTS_SUB01_PREPROC", os.path.join(PRIVATE_ROOT, "sub-01", "preproc"))
MARKERS = os.environ.get("BTS_SUB01_MARKERS", os.path.join(PRIVATE_ROOT, "sub-01", "sub-01_biopsy-labels.json"))
OUT = os.path.join(RUNS, "predictions", "sub01_locked")


def _require(path, label):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"خطا: {label} معتبر لازم است: {path}")


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _positions(center, affine, shape):
    zero = {"requested_mm": np.zeros(3), "realized_mm": np.zeros(3),
            "ijk": tuple(int(x) for x in center), "clipped": False}
    out = [("center", 0, tuple(int(x) for x in center), zero)]
    for radius in (3, 4):
        for ax in range(3):
            for sign in (-1, 1):
                delta = np.zeros(3); delta[ax] = sign * radius
                meta = realized_perturbation(center, affine, delta, shape)
                out.append((f"r{radius}_ax{ax}_{'p' if sign>0 else 'm'}", radius,
                            tuple(meta["ijk"]), meta))
    return out


def _normal_audit(mask, normal_marker, affine):
    if normal_marker is None:
        return None
    center = np.asarray(normal_marker["voxel"], int)
    radius = float(normal_marker.get("radius_mm", 3.0))
    inv_scale = np.linalg.norm(affine[:3, :3], axis=0)
    rv = np.maximum(1, np.ceil(radius / np.maximum(inv_scale, 1e-6)).astype(int))
    lo = np.maximum(center-rv, 0); hi = np.minimum(center+rv+1, mask.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))
    coords = np.indices(tuple((hi-lo).tolist())).reshape(3,-1).T + lo
    xyz = nib.affines.apply_affine(affine, coords)
    cxyz = nib.affines.apply_affine(affine, center)
    sphere = np.linalg.norm(xyz-cxyz, axis=1) <= radius
    vals = mask[tuple(coords.T)][sphere]
    return {"marker_id": normal_marker["id"],
            "center_ijk": center.tolist(),
            "center_excluded": bool(not mask[tuple(center)]),
            "sphere_voxels": int(len(vals)),
            "sphere_overlap_voxels": int(vals.sum()),
            "sphere_overlap_fraction": float(vals.mean()) if len(vals) else None}


def _run_prompt(runner, ijk, ref, fusion_net, device, learned):
    reset_peak_memory(device); t0 = time.perf_counter()
    if learned:
        cands, qualities = runner.run_prompt(ijk, return_quality=True)
        prob, stability = learned_fusion(
            fusion_net, cands, qualities, ijk, ref, runner=runner, device=device)
    else:
        cands = runner.run_prompt(ijk)
        prob, stability = simple_fusion(cands), None
    elapsed = time.perf_counter() - t0
    mask, fail = postprocess(prob, ijk)
    if mask is None:
        mask = np.zeros(prob.shape, dtype=bool)
    return prob.astype(np.float32), mask.astype(bool), bool(fail), stability, \
        float(elapsed), memory_snapshot(device)


def _save_nii(path, arr, ref):
    nib.save(nib.Nifti1Image(arr, ref.affine, ref.header), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--state", choices=["frozen", "final", "both"], default="both")
    ap.add_argument("--lora-ckpt")
    ap.add_argument("--fusion-ckpt")
    ap.add_argument("--selection-lock",
                    help="pre-test validation lock; required for final/both")
    ap.add_argument("--out-dir", default=OUT)
    a = ap.parse_args()
    selected_state = None
    if a.state in ("final", "both"):
        _require(a.lora_ckpt, "--lora-ckpt")
        _require(a.selection_lock, "--selection-lock")
        lock_doc = json.load(open(a.selection_lock))
        selected_state = lock_doc.get("selected_state")
        if selected_state not in ("state3", "state4", "state5"):
            raise SystemExit(f"unsupported selected state in lock: {selected_state}")
        if selected_state in ("state4", "state5"):
            _require(a.fusion_ckpt, "--fusion-ckpt")
        manifest_path = os.path.join(MANIFEST_DIR, "manifest_v1.json")
        points_path = os.path.join(MANIFEST_DIR, "points_test.json")
        validate_locked_test_inputs(lock_doc, manifest_path, points_path)
    output_root = os.path.abspath(a.out_dir)
    report_path = os.path.join(output_root, "sub01_report.json")
    if os.path.isdir(output_root) and os.listdir(output_root):
        status = "finalized" if os.path.exists(report_path) else "partial"
        raise SystemExit(
            f"private output directory is {status}; use a fresh --out-dir: "
            f"{output_root}")
    os.makedirs(output_root, exist_ok=True)
    provenance_extra = {
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "private_protocol": ("central frozen plus validation-selected final state "
                             "at 13 positions; internal axial +/-2 mm stability "
                             "only when state5 is selected"),
        "selected_state": selected_state,
        "markers_sha256": sha256(MARKERS),
        "selection_lock": (None if not a.selection_lock else {
            "path": os.path.abspath(a.selection_lock),
            "sha256": sha256(a.selection_lock)}),
    }
    if a.lora_ckpt:
        provenance_extra["lora_checkpoint"] = {
            "path": os.path.abspath(a.lora_ckpt), "sha256": sha256(a.lora_ckpt)}
    if a.fusion_ckpt:
        provenance_extra["fusion_checkpoint"] = {
            "path": os.path.abspath(a.fusion_ckpt), "sha256": sha256(a.fusion_ckpt)}
    write_runtime_record(os.path.join(output_root, "runtime_provenance.json"), ROOT,
                         args=a, extra=provenance_extra)

    marker_doc = json.load(open(MARKERS))
    tumor = next((m for m in marker_doc["markers"] if m["label"] == "tumor_core"), None)
    if tumor is None:
        tumor = next((m for m in marker_doc["markers"] if m["label"] != "normal"), None)
    if tumor is None: raise SystemExit("نشانگر توموری موجود نیست")
    normal = next((m for m in marker_doc["markers"] if m["label"] == "normal"), None)
    center = tuple(int(x) for x in tumor["voxel"])
    ref = nib.load(os.path.join(PREPROC, "sub-01_t1ce.nii.gz"))
    brain = nib.load(os.path.join(PREPROC, "sub-01_brainmask.nii.gz")).get_fdata() > 0
    vox_ml = float(abs(np.linalg.det(ref.affine[:3,:3]))) / 1000.0
    brain_ml = float(brain.sum()) * vox_ml
    report = {"protocol": "locked-private-evaluation-v3",
              "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
              "runtime_provenance": "runtime_provenance.json", "seed": 42,
              "tumor_marker": tumor, "normal_marker_available": normal is not None,
              "brain_volume_ml": brain_ml, "records": {}}
    center_outputs = {}

    if a.state in ("frozen", "both"):
        predictor = load_video_predictor(a.device)
        runner = CaseRunner(predictor, PREPROC, "sub-01", MODALITIES, VIEWS)
        try:
            runner.load()
            prob, mask, fail, _, elapsed, mem = _run_prompt(
                runner, center, ref, None, a.device, learned=False)
        finally:
            runner.release()
        method = "frozen_simple"; d = os.path.join(output_root, method); os.makedirs(d,exist_ok=True)
        mp=os.path.join(d,"center_mask.nii.gz"); pp=os.path.join(d,"center_prob.nii.gz")
        _save_nii(mp,mask.astype(np.uint8),ref); _save_nii(pp,prob.astype(np.float32),ref)
        report["records"][method] = [{"position":"center","radius_mm":0,
            "ijk":list(center),"failed":fail,"operational_failure":bool(operational_failure(prob,center)),
            "mask_volume_ml":float(mask.sum()*vox_ml),
            "mask_fraction_of_brain":float(mask.sum()*vox_ml/brain_ml),
            "normal_marker_audit":_normal_audit(mask,normal,ref.affine),
            "seconds":elapsed,**mem}]
        center_outputs[method]=(mask,mp)
        del predictor

    if a.state in ("final", "both"):
        predictor = load_video_predictor(a.device, weights_path=a.lora_ckpt)
        fusion_net = None
        if selected_state == "state3":
            validate_selection_lock(a.selection_lock, "lora",
                                    lora_ckpt=a.lora_ckpt)
        else:
            fusion_net, fusion_ck = load_fusion_checkpoint(a.fusion_ckpt, a.device)
            expected_stability = selected_state == "state5"
            if bool(fusion_net.use_stability) != expected_stability:
                raise SystemExit("fusion checkpoint variant disagrees with selected state")
            validate_selection_lock(
                a.selection_lock, "fusion", lora_ckpt=a.lora_ckpt,
                fusion_ckpt=a.fusion_ckpt, use_stability=expected_stability)
        runner = CaseRunner(predictor, PREPROC, "sub-01", MODALITIES, VIEWS)
        records=[]; probs={}; masks={}; center_mask=None
        positions = _positions(center, ref.affine, ref.shape)
        points = [ijk for _, _, ijk, _ in positions]
        if len(set(points)) != len(points):
            raise RuntimeError("private physical shifts collapse to duplicate voxels")
        runner.load()
        reset_peak_memory(a.device)
        batch_started = time.perf_counter()
        try:
            central_cands, central_qualities = runner.run_prompts(
                points, return_quality=True)
            central_seconds = time.perf_counter() - batch_started
            stability_packets = [None] * len(points)
            stability_diagnostics = [None] * len(points)
            stability_seconds = 0.0
            if selected_state == "state5":
                stability_started = time.perf_counter()
                stability_packets, stability_diagnostics = make_stability_many(
                    runner, central_cands, points, ref.affine)
                stability_seconds = time.perf_counter() - stability_started
            shared_seconds = (central_seconds + stability_seconds) / len(points)
            for (name, radius, ijk, perturbation), cands, qualities, packet, stab in zip(
                    positions, central_cands, central_qualities,
                    stability_packets, stability_diagnostics):
                fusion_started = time.perf_counter()
                if selected_state == "state3":
                    prob = simple_fusion(cands)
                else:
                    prob, _ = learned_fusion(
                        fusion_net, cands, qualities, ijk, ref, device=a.device,
                        stability=packet)
                fusion_seconds = time.perf_counter() - fusion_started
                mask, fail = postprocess(prob, ijk)
                if mask is None:
                    mask = np.zeros(prob.shape, dtype=bool)
                prob = prob.astype(np.float32)
                mask = mask.astype(bool)
                probs[name]=prob; masks[name]=mask
                if name=="center": center_mask=mask
                inter=int((mask & center_mask).sum()) if center_mask is not None else 0
                union=int((mask | center_mask).sum()) if center_mask is not None else 0
                denom=int(mask.sum()+center_mask.sum()) if center_mask is not None else 0
                rec={"position":name,"radius_mm":radius,"ijk":list(ijk),
                     "requested_offset_mm": list(np.asarray(perturbation["requested_mm"], float)),
                     "realized_offset_mm": list(np.asarray(perturbation["realized_mm"], float)),
                     "perturbation_clipped": bool(perturbation["clipped"]),
                     "failed":bool(fail),
                     "operational_failure":bool(operational_failure(prob,ijk)),
                     "mask_volume_ml":float(mask.sum()*vox_ml),
                     "mask_fraction_of_brain":float(mask.sum()*vox_ml/brain_ml),
                     "dice_vs_center":float(2*inter/denom) if denom else None,
                     "iou_vs_center":float(inter/union) if union else None,
                     "normal_marker_audit":_normal_audit(mask,normal,ref.affine),
                     "seconds":float(shared_seconds + fusion_seconds),
                     "central_batch_seconds":float(central_seconds),
                     "stability_batch_seconds":float(stability_seconds),
                     "fusion_only_seconds":float(fusion_seconds),
                     "batch_size":len(points),
                     "selected_state":selected_state}
                if stab is not None:
                    rec["internal_2mm_stability"] = stab
                records.append(rec)
                print(f"[sub01] final {name}: fail={fail} "
                      f"({rec['seconds']:.0f}s amortized)",flush=True)
        finally:
            runner.release()
        mem = memory_snapshot(a.device)
        for rec in records:
            rec.update(mem)
        report["records"]["final_selected"] = records
        report["selected_state"] = selected_state
        _write(report_path,report)
        d=os.path.join(output_root,f"final_{selected_state}"); os.makedirs(d,exist_ok=True)
        for name,_,_,_ in _positions(center,ref.affine,ref.shape):
            _save_nii(os.path.join(d,f"{name}_mask.nii.gz"),masks[name].astype(np.uint8),ref)
        _save_nii(os.path.join(d,"center_prob.nii.gz"),probs["center"],ref)
        for radius in (3,4):
            names=["center"]+[n for n,r,_,_ in _positions(center,ref.affine,ref.shape) if r==radius]
            arr=np.stack([probs[n] for n in names])
            marr=np.stack([masks[n] for n in names]).astype(np.float32)
            _save_nii(os.path.join(d,f"r{radius}_prob_mean.nii.gz"),arr.mean(0).astype(np.float32),ref)
            _save_nii(os.path.join(d,f"r{radius}_prob_variance.nii.gz"),arr.var(0).astype(np.float32),ref)
            _save_nii(os.path.join(d,f"r{radius}_mask_agreement.nii.gz"),
                      (marr==marr[0:1]).mean(0).astype(np.float32),ref)
            rr=[x for x in records if x["radius_mm"]==radius]
            report.setdefault("radius_summary",{})[str(radius)]={
                "n_shifted":len(rr),"failure_rate":float(np.mean([x["operational_failure"] for x in rr])),
                "mask_volume_ml_mean":float(np.mean([x["mask_volume_ml"] for x in rr])),
                "mask_volume_ml_variance":float(np.var([x["mask_volume_ml"] for x in rr])),
                "dice_vs_center_mean":float(np.mean([x["dice_vs_center"] or 0 for x in rr]))}
        center_outputs["final_selected"]=(masks["center"],os.path.join(d,"center_mask.nii.gz"))
        _save_nii(center_outputs["final_selected"][1],masks["center"].astype(np.uint8),ref)
        report["checkpoints"]={"lora":{"path":os.path.abspath(a.lora_ckpt),"sha256":sha256(a.lora_ckpt)}}
        if fusion_net is not None:
            report["checkpoints"]["fusion"]={"path":os.path.abspath(a.fusion_ckpt),
                "sha256":sha256(a.fusion_ckpt),
                "use_stability":bool(fusion_net.use_stability)}

    # کورسازی فقط هنگامی کامل است که هر دو بازو در همین اجرا موجود باشند.
    if set(center_outputs)=={"frozen_simple","final_selected"}:
        codes=np.random.default_rng(42).permutation(["A","B"]).tolist()
        mapping=dict(zip(["frozen_simple","final_selected"],codes))
        blind_dir=os.path.join(output_root,"blind_review"); os.makedirs(blind_dir,exist_ok=True)
        blind_files={}
        for method,code in mapping.items():
            mask,_=center_outputs[method]; p=os.path.join(blind_dir,f"output_{code}.nii.gz")
            _save_nii(p,mask.astype(np.uint8),ref); blind_files[code]={"path":p,"sha256":sha256(p)}
        _write(os.path.join(output_root,"blind_mapping_seed42.json"),
               {"seed":42,"mapping":mapping,"files":blind_files,
                "note":"فایل نگاشت از بسته ارسالی به پزشک جدا نگه داشته شود"})
        report["blind_review"]={"codes":sorted(blind_files),"seed":42,
                                "mapping_file":"blind_mapping_seed42.json"}
    report["completed"] = True
    report["output_root"] = output_root
    _write(report_path,report)
    print("[sub01] DONE",flush=True)


if __name__=="__main__": main()

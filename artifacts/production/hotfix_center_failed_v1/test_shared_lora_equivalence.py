#!/usr/bin/env python3
"""Validation-only numerical equivalence audit for shared Stage-06 execution."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import nibabel as nib
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from paths import BRATS_ROOT, MANIFEST_DIR
from sam21.core import load_video_predictor
from sam21.runner import CaseRunner
from sam21.evaluation import learned_fusion, load_fusion_checkpoint, make_stability
from shared_lora_evaluation import central_candidates_and_stability


def close(name, a, b, atol=3e-5, rtol=3e-5):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or not np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=False):
        delta = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
        raise AssertionError(f"{name}: non-equivalent; shapes={a.shape}/{b.shape}, max_abs={delta}")


def main():
    device = "cuda:0"
    manifest = json.load(open(os.path.join(MANIFEST_DIR, "manifest_v1.json")))
    bank = json.load(open(os.path.join(MANIFEST_DIR, "points_val.json")))
    case = manifest["split"]["val"][0]
    point = bank[case]["points"][0]
    ijk = tuple(int(x) for x in point["ijk"])
    seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
    lora = os.path.join(ROOT, "runs/checkpoints/lora_main/lora_best.pt")
    predictor = load_video_predictor(device, weights_path=lora)
    case_dir = os.path.join(BRATS_ROOT, case)

    baseline = CaseRunner(predictor, case_dir, case)
    baseline.load()
    c0, q0 = baseline.run_prompt(ijk, return_quality=True)
    s0, d0 = make_stability(baseline, c0, ijk, seg_nii.affine)
    baseline.release()
    torch.cuda.synchronize(device)

    shared = CaseRunner(predictor, case_dir, case)
    shared.load()
    c1, q1, s1, d1 = central_candidates_and_stability(shared, ijk, seg_nii.affine)
    shared.release()
    torch.cuda.synchronize(device)

    for m in c0:
        for v in c0[m]:
            close(f"candidate/{m}/{v}", c0[m][v], c1[m][v])
            close(f"quality/{m}/{v}", [q0[m][v]], [q1[m][v]], atol=1e-6, rtol=1e-6)
        for key in ("mean", "var", "abs_dev", "entropy_center", "mask_agreement",
                    "relative_volume_changes"):
            close(f"stability/{m}/{key}", s0[m][key], s1[m][key])
        close(f"stability/{m}/fail_rate", [s0[m]["fail_rate"]], [s1[m]["fail_rate"]])
        if d0["modalities"][m]["center_failed"] != d1["modalities"][m]["center_failed"]:
            raise AssertionError(f"center_failed mismatch: {m}")
        if d0["modalities"][m]["failures"] != d1["modalities"][m]["failures"]:
            raise AssertionError(f"failure flags mismatch: {m}")
    close("stability/global", [s0["global"]["overall_fail_rate"]],
          [s1["global"]["overall_fail_rate"]])

    for name in ("fusion_basic_main", "fusion_full_main"):
        ckpt = os.path.join(ROOT, "runs/checkpoints", name, "fusion_final.pt")
        net, _ = load_fusion_checkpoint(ckpt, device)
        p0, _ = learned_fusion(net, c0, q0, ijk, seg_nii, stability=(s0 if net.use_stability else None), device=device)
        p1, _ = learned_fusion(net, c1, q1, ijk, seg_nii, stability=(s1 if net.use_stability else None), device=device)
        close(f"fusion/{name}", p0, p1)
    print(json.dumps({"status": "PASS", "case": case, "point": list(ijk),
                      "checks": ["12 central candidates", "12 qualities", "stability packet", "basic fusion", "full fusion"]}))

if __name__ == "__main__":
    main()

"""Contralateral leakage: how much of the *healthy* hemisphere a segmentation claims.

Promoted from the scratchpad because it is the most reused analysis in the
project: §6c.6, §11, §12 and §14 all quote numbers this produces, and it was the
only measure available on `sub-01`, which has no reference mask. That is the
point of it — the contralateral hemisphere is normal-appearing on every modality
and contains the MRS hard negative, so **any** segmentation there is leakage by
definition, with no ground truth required. It is therefore the one axis on which
`sub-01` and BraTS can be placed in a single table.

Midline is the brain-mask centroid along the L-R axis; the lesion side is the
tumour centroid. Identical construction to `bts.brats_seeds.hemispheres` and
`bts.evaluate.evaluate_case`, so the three never disagree.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import nibabel as nib
import numpy as np


def hemispheres(brain, lesion):
    """(ipsilateral, contralateral) masks."""
    mid = float(np.where(brain)[0].mean())
    side = float(np.where(lesion)[0].mean()) if lesion.any() else mid
    ii = np.broadcast_to(np.arange(brain.shape[0])[:, None, None], brain.shape)
    ipsi = ((ii > mid) if side > mid else (ii < mid)) & brain
    return ipsi, brain & ~ipsi, mid


def analyse(seg_root, brain_path, lesion_voxel=None, marker_json=None,
            pattern="*_rw-binary-tumour.nii.gz", label="beta"):
    """Table of predicted volume vs contralateral share over a directory sweep.

    `seg_root` holds one subdirectory per parameter value (e.g. `beta-90/`).
    The lesion side comes from `marker_json`'s tumor_core marker when given,
    otherwise from `lesion_voxel`.
    """
    bm = nib.load(brain_path)
    brain = bm.get_fdata() > 0
    vox_ml = float(np.prod(bm.header.get_zooms()[:3])) / 1000

    if marker_json:
        meta = json.load(open(marker_json))
        core_i = [m["voxel"][0] for m in meta["markers"]
                  if m["label"] == "tumor_core"][0]
    else:
        core_i = lesion_voxel
    lesion = np.zeros_like(brain)
    lesion[int(core_i)] = True

    ipsi, contra, mid = hemispheres(brain, lesion)
    brain_ml = brain.sum() * vox_ml
    print(f"midline i={mid:.1f}   lesion i={core_i}   "
          f"brain {brain_ml:.0f} mL = ipsi {ipsi.sum()*vox_ml:.0f} + "
          f"contra {contra.sum()*vox_ml:.0f}\n")

    hdr = (f"{label:>9} {'tumour mL':>10} {'%brain':>7} {'ipsi mL':>9} "
           f"{'contra mL':>10} {'%contra claimed':>16} {'solver':>14}")
    print(hdr); print("-" * len(hdr))
    rows = []
    dirs = sorted(glob.glob(os.path.join(seg_root, "*")),
                  key=lambda p: float(re.search(r"(\d+(?:\.\d+)?)", os.path.basename(p)).group(1))
                  if re.search(r"\d", os.path.basename(p)) else 0.0)
    for d in dirs:
        hits = glob.glob(os.path.join(d, pattern))
        if not hits:
            continue
        val = re.search(r"(\d+(?:\.\d+)?)", os.path.basename(d))
        val = float(val.group(1)) if val else float("nan")
        t = nib.load(hits[0]).get_fdata() > 0
        mj = glob.glob(os.path.join(d, "*metrics.json"))
        conv = "?"
        if mj:
            c = json.load(open(mj[0])).get("solver_converged")
            conv = {True: "valid", False: "FAILED", None: "?"}[c]
        tot, ip, co = t.sum() * vox_ml, (t & ipsi).sum() * vox_ml, (t & contra).sum() * vox_ml
        rows.append({"value": val, "tumour_mL": tot, "ipsi_mL": ip,
                     "contra_mL": co, "solver": conv})
        print(f"{val:>9.0f} {tot:>10.1f} {tot/brain_ml*100:>6.1f}% {ip:>9.1f} "
              f"{co:>10.1f} {co/(contra.sum()*vox_ml)*100:>15.1f}% {conv:>14}")
    print("\nAny contralateral volume is leakage: that hemisphere is")
    print("normal-appearing on every modality and holds the MRS hard negative.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seg_root", help="directory of per-parameter subdirectories")
    ap.add_argument("--brain", default="derivatives/preproc/sub-01/sub-01_brainmask.nii.gz")
    ap.add_argument("--markers",
                    default="derivatives/markers/sub-01/sub-01_biopsy-labels.json")
    ap.add_argument("--pattern", default="*_rw-binary-tumour.nii.gz")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    rows = analyse(a.seg_root, a.brain, marker_json=a.markers, pattern=a.pattern)
    if a.json_out:
        json.dump(rows, open(a.json_out, "w"), indent=2, default=float)


if __name__ == "__main__":
    main()

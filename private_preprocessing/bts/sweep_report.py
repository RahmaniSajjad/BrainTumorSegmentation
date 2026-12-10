"""Consolidated sweep table with the plausibility gate applied (§6c, §14.5).

Promoted from the scratchpad: this produces §6c's 22-run cross-solver table, and
it is the only place the plausibility gate is applied uniformly across every run
ever produced for a subject. Keeping it in the repo means the gate cannot drift
between the code that writes metrics and the code that reads them.

The gate is deliberately three-part -- volume, fraction of brain, AND a solve
that returned probabilities. §6c.3 showed a run at beta=5000 that passed the
original 400 mL volume gate on an invalid solve and returned a fabricated 5/5
leave-one-out; folding validity into the gate is what stops that recurring.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import nibabel as nib
import numpy as np

GATE_ML, GATE_FRAC = 250.0, 0.15


def report(roots, brain_path, marker_json, gate_ml=GATE_ML, gate_frac=GATE_FRAC):
    from bts.leak_analysis import hemispheres
    bm = nib.load(brain_path)
    brain = bm.get_fdata() > 0
    vox_ml = float(np.prod(bm.header.get_zooms()[:3])) / 1000
    meta = json.load(open(marker_json))
    core_i = [m["voxel"][0] for m in meta["markers"] if m["label"] == "tumor_core"][0]
    lesion = np.zeros_like(brain); lesion[core_i] = True
    ipsi, contra, _ = hemispheres(brain, lesion)
    brain_ml = brain.sum() * vox_ml

    print(f"brain {brain_ml:.0f} mL   ipsi {ipsi.sum()*vox_ml:.0f} mL   "
          f"contra {contra.sum()*vox_ml:.0f} mL")
    print(f"gate: <= {gate_ml:.0f} mL AND <= {gate_frac*100:.0f}% of brain "
          f"AND the solve returned probabilities\n")
    hdr = (f"{'run':>18} {'param':>7} {'tumour mL':>10} {'%brain':>7} "
           f"{'contra mL':>10} {'solve':>8} {'PASS?':>6}")
    print(hdr); print("-" * len(hdr))
    rows = []
    for label, root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*")),
                        key=lambda p: float(re.search(r"(\d+)", os.path.basename(p)).group(1))
                        if re.search(r"\d", os.path.basename(p)) else 0.0):
            hits = glob.glob(os.path.join(d, "*tumour.nii.gz"))
            if not hits:
                continue
            m = re.search(r"(\d+)", os.path.basename(d))
            val = float(m.group(1)) if m else float("nan")
            t = nib.load(hits[0]).get_fdata() > 0
            tot = t.sum() * vox_ml
            frac = t.sum() / brain.sum()
            co = (t & contra).sum() * vox_ml
            mj = glob.glob(os.path.join(d, "*metrics.json"))
            conv = json.load(open(mj[0])).get("solver_converged") if mj else None
            if conv is None:
                conv = val <= 300          # pre-flag runs: §6c.4's measured ceiling
            ok = tot <= gate_ml and frac <= gate_frac and bool(conv)
            rows.append({"run": label, "param": val, "tumour_mL": tot,
                         "contra_mL": co, "valid": bool(conv), "pass": ok})
            print(f"{label:>18} {val:>7.0f} {tot:>10.1f} {frac*100:>6.1f}% "
                  f"{co:>10.1f} {'valid' if conv else 'FAILED':>8} "
                  f"{'yes' if ok else 'NO':>6}")
    n = sum(r["pass"] for r in rows)
    print(f"\nruns passing the {gate_ml:.0f} mL gate: {n} of {len(rows)}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+",
                    help="label=path pairs, e.g. 'cg_j-1e-3=derivatives/seg/sweep'")
    ap.add_argument("--brain", default="derivatives/preproc/sub-01/sub-01_brainmask.nii.gz")
    ap.add_argument("--markers",
                    default="derivatives/markers/sub-01/sub-01_biopsy-labels.json")
    ap.add_argument("--gate-ml", type=float, default=GATE_ML)
    a = ap.parse_args()
    roots = [tuple(r.split("=", 1)) for r in a.roots]
    report(roots, a.brain, a.markers, a.gate_ml)


if __name__ == "__main__":
    main()

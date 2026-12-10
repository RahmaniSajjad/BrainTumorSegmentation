"""Verify a BraTS release's label encoding and geometry empirically (§11.1, §12.1).

Merged from the two scratchpad scripts. Promoted because this check caught a
defect that would have invalidated a whole column of results: BraTS 2024
post-treatment renumbered the labels to 1/2/3/4 with a resection-cavity class,
where 2021 uses 1/2/4 with no label 3. A hardcoded 2021 mapping would have read
enhancing tumour as background and the cavity as enhancing tumour, silently.

The project rule this enforces: **never infer the encoding from the folder name
or the release year.** Run this on any new release before anything else.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import nibabel as nib
import numpy as np

from bts.run_brats import detect_layout


def inventory(root, n=40):
    cases = sorted(d for d in os.listdir(root)
                   if os.path.isdir(os.path.join(root, d)))
    print(f"{len(cases)} case directories under {root}")
    c0 = cases[0]
    lay = detect_layout(os.path.join(root, c0))
    sep, mod = lay["sep"], lay["mod"]
    print(f"detected layout: separator '{sep}', modality suffixes {sorted(mod)}")

    print(f"\nper-case files ({c0}):")
    for f in sorted(os.listdir(os.path.join(root, c0))):
        im = nib.load(os.path.join(root, c0, f))
        print(f"  {f:<44} {str(im.shape):<18} {im.header.get_data_dtype()}")
    inv = {v: k for k, v in mod.items()}
    im = nib.load(os.path.join(root, c0, f"{c0}{sep}{inv['t1ce']}.nii.gz"))
    print(f"\naffine:\n{im.affine}")
    print(f"zooms {im.header.get_zooms()[:3]}  axcodes {nib.aff2axcodes(im.affine)}")

    sub = cases[:n]
    print(f"\nlabel encoding, verified over {len(sub)} cases:")
    allvals, combos, vols = Counter(), Counter(), {}
    for c in sub:
        s = nib.load(os.path.join(root, c, f"{c}{sep}seg.nii.gz")).get_fdata().astype(int)
        u = tuple(sorted(int(x) for x in np.unique(s)))
        combos[u] += 1
        for v in u:
            allvals[v] += 1
        vols[c] = {v: int((s == v).sum()) for v in u if v > 0}
    print(f"  union of label values: {sorted(allvals)}")
    print(f"  cases containing each: { {k: allvals[k] for k in sorted(allvals)} }")
    for k, v in combos.most_common():
        print(f"    {k}  x{v}")

    vox_ml = float(np.prod(im.header.get_zooms()[:3])) / 1000
    print(f"\nper-class volume (mL), voxel = {vox_ml*1000:.0f} mm^3:")
    print(f"  {'label':>6} {'n cases':>8} {'median':>9} {'min':>8} {'max':>8}")
    for v in sorted(k for k in allvals if k > 0):
        arr = np.array([vols[c][v] * vox_ml for c in sub if v in vols[c]])
        print(f"  {v:>6} {len(arr):>8} {np.median(arr):>9.2f} {arr.min():>8.2f} {arr.max():>8.2f}")

    ref = nib.load(os.path.join(root, c0, f"{c0}{sep}{inv['t1ce']}.nii.gz")).get_fdata()
    oth = nib.load(os.path.join(root, c0, f"{c0}{sep}{inv['flair']}.nii.gz")).get_fdata()
    print(f"\nskull-strip / co-registration check on {c0}:")
    print(f"  exact zeros in t1ce: {(ref == 0).mean()*100:.1f}% of FOV")
    print(f"  nonzero support identical t1ce vs flair: {np.array_equal(ref>0, oth>0)}")
    print(f"  |support XOR| = {int(((ref>0) ^ (oth>0)).sum()):,} voxels")
    return {"n_cases": len(cases), "labels": {str(k): v for k, v in allvals.items()},
            "combinations": {str(k): v for k, v in combos.items()},
            "separator": sep, "shape": list(im.shape),
            "axcodes": "".join(nib.aff2axcodes(im.affine))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    res = inventory(a.root, a.n)
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()

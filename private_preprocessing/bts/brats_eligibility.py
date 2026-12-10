"""Can a BraTS case host sub-01's seed regime? (§11.4, §12.2)

Merged from the two scratchpad scripts that produced those sections, and
promoted because the eligibility rate is a *result*, not a preprocessing detail:
17.3% on the 2024 post-treatment cohort against 46.4% pre-operatively, with the
dominant blocker moving from absent enhancing/necrotic tissue to the 15 mm MRS
cube not fitting inside a thin shell of edema. That comparison is the evidence
that fewer than half of pre-operative BraTS cases could supply the supervision
sub-01 actually has.

Reports both the first-failing requirement and all failures, because a case can
fail several and the two counts answer different questions.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import nibabel as nib
import numpy as np

from bts import brats_seeds
from bts.run_brats import detect_layout


def scan(root, n, encoding, rng_seed=0, verbose=True):
    cases = sorted(d for d in os.listdir(root)
                   if os.path.isdir(os.path.join(root, d)))[:n]
    ok, skipped, first, allf = [], [], Counter(), Counter()
    for c in cases:
        cd = os.path.join(root, c)
        lay = detect_layout(cd)
        sep, mod = lay["sep"], lay["mod"]
        seg_img = nib.load(os.path.join(cd, f"{c}{sep}seg.nii.gz"))
        brain = brats_seeds.brain_mask_from(
            [os.path.join(cd, f"{c}{sep}{m}.nii.gz") for m in mod])
        rng = np.random.default_rng(rng_seed)
        out, rec = brats_seeds.simulate(seg_img.get_fdata().astype(int), brain,
                                        seg_img.header.get_zooms(), encoding,
                                        rng, sparse=True)
        if out is None:
            skipped.append({"case": c, "reasons": rec["skipped"],
                            "counts_mL": rec["counts_mL"]})
            first[rec["skipped"][0].split(":")[0]] += 1
            for r in rec["skipped"]:
                allf[r.split(":")[0]] += 1
        else:
            ok.append(c)
        if verbose:
            print(f"{c}  {'OK' if out is not None else 'SKIP'}", flush=True)

    print(f"\neligible {len(ok)} / {len(cases)}  ({len(ok)/max(len(cases),1)*100:.1f}%)")
    print("first failing requirement:")
    for k, v in first.most_common():
        print(f"  {k:<24} {v}")
    print("all failures (a case can fail several):")
    for k, v in allf.most_common():
        print(f"  {k:<24} {v}")
    return {"eligible": ok, "skipped": skipped, "first": dict(first),
            "all": dict(allf), "n_scanned": len(cases), "encoding": encoding}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=110)
    ap.add_argument("--encoding", default="brats2021",
                    choices=list(brats_seeds.ENCODINGS))
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    res = scan(a.root, a.n, a.encoding, a.rng_seed)
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=2)
        print(f"wrote {a.json_out}")


if __name__ == "__main__":
    main()

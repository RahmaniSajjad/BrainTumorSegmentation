"""Stage 3 pilot -- run the sub-01 random walker regime on BraTS and score it.

Two conditions, and the contrast between them is the experiment:

  A  sparse   sub-01's exact supervision: 6 x 3 mm spheres + 3 x 15 mm cubes.
  B  dense    seeds from eroded ground truth. Not a realistic regime -- it uses
              the answer -- but it bounds what random walker can do when
              supervision is *not* the limiting factor.

A vs B separates "the method is weak" from "the supervision is insufficient".
That distinction is the point of the chapter, so both run on identical images,
identical solver, identical beta.

The solve deliberately calls bts.segment_rw's own `rescale_to_unit`, `crop_to`
and `solve` rather than reimplementing them, so the BraTS numbers and the
sub-01 numbers come from the same code path and remain comparable.

Channels are FLAIR/T1ce/T2 only. sub-01's section 6c run also used ADC, which
BraTS does not have; see section 11 for the sub-01 three-channel re-run that
makes the two directly comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import nibabel as nib
import numpy as np

from bts import brats_seeds, evaluate, postprocess, segment_rf
from bts.segment_rw import crop_to, rescale_to_unit, solve

# The two releases use different modality suffixes AND different separators:
#   2024 PTG : BraTS-GLI-00020-100-t1c.nii.gz     hyphen, t1n/t1c/t2w/t2f
#   2021     : BraTS2021_00000_t1ce.nii.gz        underscore, t1/t1ce/t2/flair
# Detected per case rather than configured, so one runner serves both.
LAYOUTS = [
    {"sep": "-", "mod": {"t2f": "flair", "t1c": "t1ce", "t2w": "t2", "t1n": "t1"}},
    {"sep": "_", "mod": {"flair": "flair", "t1ce": "t1ce", "t2": "t2", "t1": "t1"}},
]
DEFAULT_CHANNELS = ["flair", "t1ce", "t2"]

# Encoding -> region definitions. Kept beside the layout table so the two
# release-specific facts live together.
REGIONS_FOR = {
    "brats2024_ptg": evaluate.REGIONS_2024_PTG,
    "brats2021": evaluate.REGIONS_2021,
}


def detect_layout(case_dir):
    case = os.path.basename(case_dir.rstrip("/"))
    for lay in LAYOUTS:
        if os.path.exists(os.path.join(case_dir, f"{case}{lay['sep']}seg.nii.gz")):
            probe = next(k for k, v in lay["mod"].items() if v == "t1ce")
            if os.path.exists(os.path.join(case_dir, f"{case}{lay['sep']}{probe}.nii.gz")):
                return lay
    raise FileNotFoundError(
        f"{case_dir}: no recognised BraTS layout (tried "
        f"{[l['sep'] for l in LAYOUTS]} separators)")


def load_case(case_dir, channels):
    case = os.path.basename(case_dir.rstrip("/"))
    lay = detect_layout(case_dir)
    sep, mod = lay["sep"], lay["mod"]
    inv = {v: k for k, v in mod.items()}
    paths = [os.path.join(case_dir, f"{case}{sep}{inv[c]}.nii.gz") for c in channels]
    vols = [nib.load(p).get_fdata().astype(np.float32) for p in paths]
    seg_img = nib.load(os.path.join(case_dir, f"{case}{sep}seg.nii.gz"))
    brain = brats_seeds.brain_mask_from(
        [os.path.join(case_dir, f"{case}{sep}{m}.nii.gz") for m in mod])
    return (case, np.stack(vols, -1), seg_img.get_fdata().astype(int),
            brain, seg_img)


def run_one(case_dir, beta, rng_seed, dense, channels, encoding, tol, solver,
            method="rw", rf_threshold=0.5, post=None):
    case, data, seg, brain, seg_img = load_case(case_dir, channels)
    zooms = seg_img.header.get_zooms()
    vox_ml = float(np.prod(zooms[:3])) / 1000

    rng = np.random.default_rng(rng_seed)
    out, rec = brats_seeds.simulate(seg, brain, zooms, encoding, rng,
                                    sparse=not dense)
    if out is None:
        return {"case": case, "status": "skipped", "reasons": rec["skipped"],
                "counts_mL": rec["counts_mL"]}

    if dense:
        seeds_bio, mrs = out, None
    else:
        seeds_bio, mrs = out

    # segment_rw's seed convention: class 1 = tumour, class 2 = background.
    s = np.zeros(seg.shape, np.int32)
    tum = np.isin(seeds_bio, [1, 2, 3, 4])
    bg = seeds_bio == 5
    if mrs is not None:
        tum |= mrs == brats_seeds.MRS_CODE["edema"]
        bg |= mrs == brats_seeds.MRS_CODE["normal"]
    s[tum] = 1
    s[bg] = 2

    extra = {}
    if method == "rf":
        # No cropping: the RF is per-voxel, so there is nothing to gain, and the
        # symmetry feature needs the full L-R extent to mirror across.
        dfull = rescale_to_unit(data, brain)
        t0 = time.time()
        prob, info = segment_rf.fit_predict(dfull, brain, s, zooms)
        dt = time.time() - t0
        if prob is None:
            return {"case": case, "status": "seed_collapse", "method": "rf"}
        pred = (prob >= rf_threshold) & brain
        # An RF probability is always in [0,1] by construction, so the validity
        # flag the random walker needs cannot fail here. Recorded as True so the
        # two methods aggregate through the same filter.
        probs_valid = True
        extra = {"rf_threshold": rf_threshold,
                 "sweep": segment_rf.threshold_sweep(
                     prob, brain, seg, zooms, evaluate.evaluate_case,
                     REGIONS_FOR[encoding]),
                 **{k: v for k, v in info.items() if k != "feature_names"}}
        if post:
            # Stage 4c. Computed in the same run as the raw prediction: the RF
            # probability map is the expensive part, so producing all three
            # ablation steps here costs one pass instead of three.
            steps, refined = postprocess.ablation(
                prob, dfull, brain, seg, zooms, evaluate.evaluate_case,
                evaluate.hd95, REGIONS_FOR[encoding], rf_threshold)
            extra["ablation"] = steps
            if post == "crf":
                pred = (refined >= rf_threshold) & brain
                pred = postprocess.largest_components(pred)
            elif post == "cc":
                pred = postprocess.largest_components(pred)
    else:
        box = crop_to(brain)
        d = rescale_to_unit(data, brain)[box]
        b, sc = brain[box], s[box]

        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lab = solve(d, sc, b, beta, tol, solver)
        dt = time.time() - t0
        if lab is None:
            return {"case": case, "status": "seed_collapse"}
        probs_valid = not any("probability range is outside" in str(w.message)
                              for w in caught)

        full = np.zeros(brain.shape, np.uint8)
        full[box] = lab.astype(np.uint8)
        full[~brain] = 0
        pred = (full > 0) & (full != 2)

    # Region definitions must follow the encoding, not a default. Scoring 2021
    # (ET = 4) with the 2024 map (ET = 3) would score enhancing tumour against
    # a label that does not exist in the file and silently return Dice 0.
    m = evaluate.evaluate_case(pred, seg, brain, zooms, REGIONS_FOR[encoding])
    m.update({"case": case, "status": "ok", "method": method,
              "post": post or "none", "beta": beta,
              "solver": solver, "tol": tol, "seconds": round(dt, 1),
              "rng_seed": rng_seed,
              "condition": "B_dense" if dense else "A_sparse",
              "probabilities_valid": bool(probs_valid),
              "seed_tumour_voxels": int(tum.sum()),
              "seed_background_voxels": int(bg.sum()),
              "seed_frac_of_brain": round(float(tum.sum() + bg.sum())
                                          / max(brain.sum(), 1), 5)})
    m.update(extra)
    return m, pred, seg, brain, seg_img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("out_json")
    ap.add_argument("--beta", type=float, default=90.0)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--channels", nargs="*", default=DEFAULT_CHANNELS)
    ap.add_argument("--encoding", default="brats2024_ptg")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--solver", default="cg_mg")
    ap.add_argument("--save-pred", default=None)
    ap.add_argument("--method", choices=["rw", "rf"], default="rw",
                    help="rw = random walker (Stage 4). rf = Random Forest "
                         "(Stage 4b) -- same seeds and harness, but emits a "
                         "per-voxel probability, so it CAN abstain. That is the "
                         "mechanism test for the leak explanation in 6c.6/12.8.")
    ap.add_argument("--rf-threshold", type=float, default=0.5)
    ap.add_argument("--post", choices=["none", "cc", "crf"], default="none",
                    help="Stage 4c spatial regularisation applied to the RF "
                         "probability map. Any value other than none also "
                         "records the full raw -> +cc -> +crf ablation.")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Condition A only: independent RNG draws per case. The "
                         "regime is *defined* by random seed placement, so a "
                         "single draw is a sample of one. Ignored with --dense, "
                         "which has no randomness.")
    ap.add_argument("--cases-file", default=None,
                    help="Restrict to these case ids, one per line. Use this to "
                         "run condition B on exactly condition A's cases -- "
                         "without it the two land on different sets, because B "
                         "never skips (see PIPELINE section 11.6).")
    a = ap.parse_args()

    if a.dense and a.repeats != 1:
        print("note: --dense seeds from eroded ground truth and is deterministic; "
              "forcing --repeats 1")
        a.repeats = 1

    if a.cases_file:
        want = [ln.strip() for ln in open(a.cases_file) if ln.strip()]
        cases = [c for c in want if os.path.isdir(os.path.join(a.root, c))]
        missing = [c for c in want if not os.path.isdir(os.path.join(a.root, c))]
        if missing:
            print(f"note: {len(missing)} case(s) in --cases-file not present: {missing[:5]}")
    else:
        cases = sorted(os.listdir(a.root))

    rows, done = [], 0
    for c in cases:
        if done >= a.limit:
            break
        cd = os.path.join(a.root, c)
        if not os.path.isdir(cd):
            continue

        # Eligibility is a property of the case, not of the draw, so a skip on
        # the first draw skips the case -- but a *later* draw can still fail
        # (e.g. three distinct edema points not available), and that is recorded
        # per draw rather than discarding the case.
        case_rows, scored_any = [], False
        for rep in range(a.repeats):
            seed = a.rng_seed + 1000 * rep
            r = run_one(cd, a.beta, seed, a.dense, a.channels, a.encoding,
                        a.tol, a.solver, a.method, a.rf_threshold,
                        None if a.post == "none" else a.post)
            if isinstance(r, dict):
                r["draw"] = rep
                r["rng_seed"] = seed
                case_rows.append(r)
                if rep == 0:
                    print(f"  {c}  {r['status']}: {r.get('reasons')}")
                    break
                continue
            m, pred, seg, brain, seg_img = r
            m["draw"] = rep
            case_rows.append(m)
            scored_any = True
            flag = "" if m["probabilities_valid"] else "  !! INVALID PROBABILITIES"
            print(f"  {c} [draw {rep}] WT {m['WT_dice']:.3f}  TC {m['TC_dice']:.3f}  "
                  f"ET {m['ET_dice']:.3f}  pred {m['pred_mL']:.0f} mL "
                  f"({m['pred_frac_of_brain']*100:.0f}%)  "
                  f"contra {m['contralateral_mL']:.0f} mL  {m['seconds']:.0f}s{flag}",
                  flush=True)
            if a.save_pred and rep == 0:
                os.makedirs(a.save_pred, exist_ok=True)
                tag = ("dense" if a.dense else "sparse") + \
                      ("" if a.method == "rw" else "-rf")
                nib.save(nib.Nifti1Image(pred.astype(np.uint8), seg_img.affine),
                         os.path.join(a.save_pred, f"{c}_pred-{tag}.nii.gz"))
        rows.extend(case_rows)
        if scored_any:
            done += 1
        # Written after every case so a 6-hour detached run is never lost --
        # but marked incomplete, so an analysis cannot mistake it for finished.
        evaluate.write_runs(a.out_json, rows, complete=False)

    evaluate.write_runs(a.out_json, rows, complete=True)
    nsc = sum(1 for r in rows if r.get("status") == "ok")
    print(f"\nwrote {a.out_json}  ({done} cases scored, {nsc} runs, "
          f"{sum(1 for r in rows if r.get('status')=='skipped')} skips)")


if __name__ == "__main__":
    main()

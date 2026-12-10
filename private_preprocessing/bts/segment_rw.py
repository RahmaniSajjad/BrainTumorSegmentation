"""Stage 4 baseline: random walker segmentation seeded from biopsy + MRS labels.

Random walker (Grady 2006) builds a graph over voxels with edge weights
w_ij = exp(-beta * (g_i - g_j)^2), then for each unlabelled voxel solves for the
probability that a walker released from it reaches each seed label first. It is
**training-free** -- it operates on one image with its seeds, so running it on a
single case is methodologically ordinary, not an n=1 result.

It suits this dataset specifically because it requires *both* foreground and
background seeds. Most weakly-supervised work has to fabricate the background
(image corners, eroded masks). Here the background is histologically confirmed
(`normal` biopsy marker) and spectroscopically confirmed (contralateral MRS
voxel).

EVALUATION -- read before trusting any number this prints.

No Dice is computed: there is no reference mask for this subject.

Plain "is the marker inside the segmentation?" is **circular** for any marker
used as a seed: a foreground seed is assigned foreground by construction, so it
scores 1.0 whether or not the method works. Those numbers are printed as
`coverage` and explicitly flagged as untested.

The real test is leave-one-marker-out (`--loo`): remove one marker from the
seeds, re-solve, and ask whether the segmentation still reaches it. That marker
contributed nothing, so its assignment is a genuine prediction. One patient, so
this validates seed *propagation*, not generalisation -- it cannot substitute
for Dice against reference masks.

Usage:
    python -m bts.segment_rw derivatives/preproc/sub-01 derivatives/seg/sub-01 \
        --subject sub-01 --markers derivatives/markers/sub-01 \
        --anchors derivatives/anchors/sub-01 --loo
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import nibabel as nib
import numpy as np
from skimage.segmentation import random_walker

# Channels the graph weights are computed from. FLAIR defines whole-tumour
# extent, T1ce the enhancing core, ADC separates cellular core from free water.
DEFAULT_CHANNELS = ["flair", "t1ce", "t2", "adc"]

BIOPSY = {"tumor_core": 1, "necrosis": 2, "infiltrative_edema": 3,
          "reactive_edema": 4, "normal": 5}
MRS = {"tumor": 1, "edema": 2, "necrosis": 3, "normal": 4, "water_ref": 5, "csi": 6}


def load_channels(preproc_dir, subject, channels):
    vols, used = [], []
    for c in channels:
        p = os.path.join(preproc_dir, f"{subject}_{c}.nii.gz")
        if os.path.exists(p):
            vols.append(nib.load(p).get_fdata().astype(np.float32))
            used.append(c)
    if not vols:
        raise SystemExit("none of the requested channels were found")
    return np.stack(vols, axis=-1), used


def rescale_to_unit(data, brain):
    """Per-channel rescale to [0,1] using in-brain percentiles.

    Preprocessed volumes are z-scores, so per-channel ranges differ. Random
    walker's beta is scale-sensitive and its conventional values assume roughly
    unit-range data, so a common scale must be imposed first.
    """
    out = np.zeros_like(data)
    for c in range(data.shape[-1]):
        v = data[..., c]
        lo, hi = np.percentile(v[brain], [1, 99])
        out[..., c] = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def build_seeds(shape, biopsy, mrs, mode: str):
    """0 = unlabelled, >0 = class seed.

    mode 'binary' -> 1 tumour (any abnormal), 2 background
    mode 'multi'  -> 1 core+necrosis, 2 edema, 3 background
    """
    s = np.zeros(shape, dtype=np.int32)
    bg = biopsy == BIOPSY["normal"]
    if mrs is not None:
        bg |= mrs == MRS["normal"]

    if mode == "binary":
        tum = np.isin(biopsy, [BIOPSY["tumor_core"], BIOPSY["necrosis"],
                               BIOPSY["infiltrative_edema"], BIOPSY["reactive_edema"]])
        if mrs is not None:
            tum |= (mrs == MRS["edema"]) | (mrs == MRS["tumor"])
        s[tum] = 1
        s[bg] = 2
    else:
        core = np.isin(biopsy, [BIOPSY["tumor_core"], BIOPSY["necrosis"]])
        edema = np.isin(biopsy, [BIOPSY["infiltrative_edema"], BIOPSY["reactive_edema"]])
        if mrs is not None:
            edema |= mrs == MRS["edema"]
        s[core] = 1
        s[edema] = 2
        s[bg] = 3
    return s


def crop_to(brain, pad=4):
    idx = np.where(brain)
    lo = [max(int(i.min()) - pad, 0) for i in idx]
    hi = [int(i.max()) + pad + 1 for i in idx]
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def solve(d, seeds, brain, beta, tol=1e-3, solver="cg_j"):
    """One random walker solve on the cropped grid. None if seeds collapsed.

    `tol` is the CG convergence tolerance. It matters more than it looks: the
    conjugate-gradient solve gets harder as beta rises (the system stiffens),
    and at the default 1e-3 skimage silently returns a non-converged answer,
    warning only that the recovered probabilities fell outside [0, 1]. Those
    runs still print a volume, and the volume looks *better* -- smaller -- which
    is exactly the wrong direction to be wrong in. Any beta above ~100 here
    needs a tighter tol before its number means anything.

    `solver` selects skimage's backend. "cg_j" (Jacobi-preconditioned CG) is the
    default but stalls badly as beta rises: the system stiffens and CG needs
    enormous iteration counts. "cg_mg" uses an algebraic-multigrid
    preconditioner (requires pyamg) and reaches the same tolerance orders of
    magnitude faster -- in practice the only way to get a *converged* answer at
    high beta on this volume.
    """
    s = seeds.copy()
    s[~brain] = -1                     # exclude non-brain from the diffusion
    if len(np.unique(s[s > 0])) < 2:
        return None
    return random_walker(d, s, beta=beta, mode=solver, tol=tol, channel_axis=-1)


def coverage(tumour, biopsy, mrs) -> dict:
    """Fraction of each labelled region inside the tumour segmentation.

    CIRCULAR for markers used as seeds -- see module docstring. Kept for
    completeness and reported as untested.
    """
    out = {}
    for name, code in BIOPSY.items():
        m = biopsy == code
        if m.sum():
            out[f"biopsy_{name}"] = round(float(tumour[m].mean()), 3)
    if mrs is not None:
        for name in ("edema", "normal"):
            m = mrs == MRS[name]
            if m.sum():
                out[f"mrs_{name}"] = round(float(tumour[m].mean()), 3)
    return out


def loo_evaluate(d, brain, seeds, biopsy, mrs, beta, mode, tol=1e-3, solver="cg_j") -> dict:
    """Leave-one-marker-out. The only non-circular test available without GT."""
    bg_label = 2 if mode == "binary" else 3
    res = {}
    for name, code in BIOPSY.items():
        held = biopsy == code
        if held.sum() == 0:
            continue
        s = seeds.copy()
        s[held] = 0                    # withhold this marker entirely
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lab = solve(d, s, brain, beta, tol, solver)
        cg_converged = not any("convergence to tolerance not achieved" in str(w.message)
                               for w in caught)
        probabilities_valid = not any("probability range is outside" in str(w.message)
                                      for w in caught)
        if lab is None:
            res[name] = {"error": "seed classes collapsed without this marker",
                         "solver_converged": cg_converged,
                         "probabilities_valid": probabilities_valid}
            continue
        tum = (lab > 0) & (lab != bg_label)
        frac = float(tum[held].mean())
        want_tumour = name != "normal"
        res[name] = {
            "predicted_tumour_frac": round(frac, 3),
            "expected": "tumour" if want_tumour else "background",
            "correct": bool(frac > 0.5) if want_tumour else bool(frac < 0.5),
            "solver_converged": cg_converged,
            "probabilities_valid": probabilities_valid,
        }
        print(f"    held out {name:20s} -> tumour frac {frac:.2f}  "
              f"expect {'tumour' if want_tumour else 'background':10s} "
              f"{'OK' if res[name]['correct'] else 'MISS'}")
    return res


def run(preproc_dir, out_dir, subject, markers_dir, anchors_dir, mode="binary",
        beta=90.0, channels=None, downsample=1, do_loo=False, tol=1e-3, solver="cg_j"):
    os.makedirs(out_dir, exist_ok=True)
    channels = channels or DEFAULT_CHANNELS

    ref = nib.load(os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz"))
    brain = nib.load(os.path.join(preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0
    data, used = load_channels(preproc_dir, subject, channels)
    print(f"channels: {used}")

    biopsy = nib.load(os.path.join(
        markers_dir, f"{subject}_biopsy-labels.nii.gz")).get_fdata().astype(int)
    mrs = None
    if anchors_dir:
        p = os.path.join(anchors_dir, f"{subject}_mrs-anchors.nii.gz")
        if os.path.exists(p):
            mrs = nib.load(p).get_fdata().astype(int)

    seeds = build_seeds(brain.shape, biopsy, mrs, mode)
    for lab in sorted(int(x) for x in np.unique(seeds) if x):
        print(f"  seed class {lab}: {int((seeds == lab).sum())} voxels")

    # Crop to brain, optionally downsample: random walker solves a sparse system
    # with one unknown per voxel, so the full 10.2M-voxel FOV is wasteful.
    box = crop_to(brain)
    sl = tuple(slice(s.start, s.stop, downsample) for s in box)
    d = rescale_to_unit(data, brain)[sl]
    b, s = brain[sl], seeds[sl]
    bio_s, mrs_s = biopsy[sl], (mrs[sl] if mrs is not None else None)
    print(f"  working volume: {b.shape}  ({int(b.sum())} brain voxels, ds={downsample})")

    # skimage reports non-convergence as a warning on stderr and then returns a
    # perfectly ordinary-looking label volume. Captured here so it lands in the
    # metrics file instead of scrolling past: a non-converged solve produces a
    # *smaller*, more plausible-looking tumour, so this must not be missable.
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lab = solve(d, s, b, beta, tol, solver)
    # Two separate failures, both raised as warnings and both survivable:
    #   - "Conjugate gradient convergence ... not achieved": scipy info > 0.
    #   - "probability range is outside [0, 1]": the returned values are not
    #     probabilities, so the argmax that follows is meaningless.
    # The second is the one that matters and the first alone does not imply it,
    # so both are checked.
    # These are recorded separately on purpose. CG never reaches rtol=1e-6 on
    # this volume at any beta -- even beta=90 exhausts 400 iterations -- so
    # info>0 alone would condemn the runs that are actually fine. What decides
    # usability is whether the returned values are still probabilities: at
    # beta<=300 they stay within ~2% of [0,1], at beta=5000 they span
    # [-1.86, 2.57] and the argmax over them means nothing.
    cg_converged = not any("convergence to tolerance not achieved" in str(w.message)
                           for w in caught)
    converged = not any("probability range is outside" in str(w.message)
                        for w in caught)
    dt = time.time() - t0
    if lab is None:
        raise SystemExit("fewer than two seed classes survived cropping")
    print(f"  random walker: {dt:.0f}s   solver={solver}  tol={tol:g}   "
          f"{'probabilities valid' if converged else 'INVALID PROBABILITIES'}"
          f"{'' if cg_converged else '  (CG hit maxiter)'}")
    if not converged:
        print("     !! the recovered values are not probabilities -- they fall")
        print("        outside [0,1]. The argmax taken over them is meaningless, and")
        print("        the failure SHRINKS the tumour, so it looks like an improvement.")
        print("        Lowering --tol does not help: the weights have underflowed to")
        print("        skimage's 1e-10 floor and the graph has fragmented.")

    bg_label = 2 if mode == "binary" else 3
    tumour_small = (lab > 0) & (lab != bg_label)

    # Back to the full grid
    full = np.zeros(brain.shape, dtype=np.uint8)
    if downsample == 1:
        full[box] = lab.astype(np.uint8)
    else:
        from scipy.ndimage import zoom
        tgt = tuple(bo.stop - bo.start for bo in box)
        up = zoom(lab.astype(np.float32), [t / sh for t, sh in zip(tgt, lab.shape)],
                  order=0).astype(np.uint8)
        up = up[:tgt[0], :tgt[1], :tgt[2]]
        full[box] = np.pad(up, [(0, t - u) for t, u in zip(tgt, up.shape)], mode="edge")
    full[~brain] = 0
    tumour = (full > 0) & (full != bg_label)

    nib.save(nib.Nifti1Image(full, ref.affine, ref.header),
             os.path.join(out_dir, f"{subject}_rw-{mode}-labels.nii.gz"))
    nib.save(nib.Nifti1Image(tumour.astype(np.uint8), ref.affine, ref.header),
             os.path.join(out_dir, f"{subject}_rw-{mode}-tumour.nii.gz"))

    vox_ml = float(np.prod(ref.header.get_zooms()[:3])) / 1000
    metrics = {
        "subject": subject, "mode": mode, "beta": beta, "channels": used,
        "downsample": downsample, "seconds": round(dt, 1),
        "tol": tol, "solver": solver,
        "cg_converged": bool(cg_converged),
        "probabilities_valid": bool(converged),
        # Solver convergence and probability validity are distinct diagnostics.
        "solver_converged": bool(cg_converged),
        "tumour_ml": round(float(tumour.sum()) * vox_ml, 1),
        "brain_ml": round(float(brain.sum()) * vox_ml, 1),
        "tumour_frac_of_brain": round(float(tumour.sum()) / max(brain.sum(), 1), 4),
        "coverage_CIRCULAR_seeds_not_a_test": coverage(tumour, biopsy, mrs),
    }
    # Plausibility gate. A glioma with its edema is typically 50-250 mL. If the
    # segmentation runs much larger, the walker has leaked -- and then every
    # "marker is inside the mask" test passes trivially, including leave-one-out,
    # because almost everything is inside the mask. Volume must be read first.
    # A non-converged solve can never be "plausible": its volume is not a
    # measurement of anything. Folded into the gate so the two cannot be read
    # apart -- the failure mode is a small, healthy-looking volume.
    # 250 mL is the top of the stated clinical range for a glioma with its
    # edema. The previous 400 mL threshold was looser than the range the same
    # docstring quotes, which let a 362 mL result report as plausible.
    frac = metrics["tumour_frac_of_brain"]
    metrics["plausible_volume"] = bool(metrics["tumour_ml"] <= 250
                                       and frac <= 0.15 and converged)
    print(f"\n  tumour: {metrics['tumour_ml']} mL "
          f"({frac*100:.1f}% of brain [{metrics['brain_ml']} mL])")
    if not metrics["plausible_volume"]:
        print("  !! IMPLAUSIBLE VOLUME - a glioma with edema is typically 50-250 mL.")
        print("     The walker has leaked. Coverage and leave-one-out tests below")
        print("     will pass trivially and mean nothing.")
        print("     Raising --beta does NOT fix this on 1 mm multi-channel data:")
        print("     above beta~300 the weights underflow to skimage's 1e-10 floor,")
        print("     the graph fragments into seed-free components, and the volume")
        print("     shrinks only because those voxels stop having a defined answer.")

    if do_loo:
        print("\n  leave-one-marker-out (the only non-circular test):")
        loo = loo_evaluate(d, b, s, bio_s, mrs_s, beta, mode, tol, solver)
        metrics["leave_one_out"] = loo
        ok = sum(1 for v in loo.values() if v.get("correct"))
        n = sum(1 for v in loo.values() if "correct" in v)
        metrics["loo_correct"] = f"{ok}/{n}"
        print(f"    -> {ok}/{n} held-out markers predicted correctly")
    else:
        print("\n  (no --loo: nothing here tests the method, seeds are circular)")

    with open(os.path.join(out_dir, f"{subject}_rw-{mode}-metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preproc_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--markers", required=True)
    ap.add_argument("--anchors", default=None)
    ap.add_argument("--mode", choices=["binary", "multi"], default="binary")
    ap.add_argument("--beta", type=float, default=90.0)
    ap.add_argument("--channels", nargs="*", default=None)
    ap.add_argument("--downsample", type=int, default=1)
    ap.add_argument("--loo", action="store_true",
                    help="Leave-one-marker-out evaluation. Costs one extra solve "
                         "per marker (6 here) but is the only honest test.")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="CG convergence tolerance. The skimage default (1e-3) "
                         "does NOT converge here for beta above ~100 and returns "
                         "a too-small tumour without failing. Use 1e-6 for any "
                         "beta worth reporting.")
    ap.add_argument("--solver", choices=["cg_j", "cg_mg", "bf"], default="cg_j",
                    help="skimage backend. cg_mg (needs pyamg) is far faster to "
                         "converge at high beta; cg_j stalls there.")
    a = ap.parse_args()
    run(a.preproc_dir, a.out_dir, a.subject, a.markers, a.anchors,
        a.mode, a.beta, a.channels, a.downsample, a.loo, a.tol, a.solver)


if __name__ == "__main__":
    main()

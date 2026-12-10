"""Stage 3 -- reproduce sub-01's supervision regime on a BraTS case.

sub-01 has no reference mask, so no overlap metric can ever be computed on it
(docs/PIPELINE.md section 6c). BraTS has expert masks. The bridge is to give a
BraTS case *exactly* the supervision sub-01 has -- same number of seeds, same
geometry, same sparsity -- and measure what that regime costs in Dice.

sub-01's regime, from derivatives/markers and derivatives/anchors:

    tumor_core          1 x 3 mm sphere    enhancing tumour
    necrosis            1 x 3 mm sphere    necrotic / non-enhancing core
    infiltrative_edema  2 x 3 mm sphere    edema
    reactive_edema      1 x 3 mm sphere    edema
    normal              1 x 3 mm sphere    healthy, contralateral to the lesion
    MRS edema           1 x 15 mm cube     edema
    MRS normal          2 x 15 mm cube     healthy, at least one contralateral

LABEL ENCODING IS NOT ASSUMED. This module takes an explicit mapping from
region name to label value(s); `bts.brats_inventory` verifies what a given
release actually uses. The BraTS 2024 post-treatment release in use here is
1=NETC, 2=SNFH, 3=ET, 4=resection cavity -- note there is no gap at 3, unlike
the 2021 release (1=NCR/NET, 2=ED, 4=ET), so a hardcoded 2021 mapping would
silently mislabel every case.

LIMITATION, and it is exactly the distinction sub-01 has and BraTS lacks: BraTS
does not separate infiltrative from reactive edema. All three edema seeds are
therefore drawn from the single edema class. The infiltrative/reactive split is
the finer-grained labelling sub-01 contributes and cannot be simulated here.

Sampling is random, so one draw is a sample of one -- use `--repeats` and report
spread rather than a single number.
"""
from __future__ import annotations

import argparse
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

# Seed codes written into the output volume. Deliberately the same codes
# bts.segment_rw already understands for biopsy markers and MRS boxes, so the
# existing solver reads a simulated case with no special-casing.
BIOPSY_CODE = {"tumor_core": 1, "necrosis": 2, "infiltrative_edema": 3,
               "reactive_edema": 4, "normal": 5}
MRS_CODE = {"tumor": 1, "edema": 2, "necrosis": 3, "normal": 4}

SPHERE_RADIUS_MM = 3.0
MRS_CUBE_MM = 15.0

# BraTS 2024 post-treatment glioma (verified empirically, see section 11).
BRATS2024_PTG = {
    "enhancing": (3,),
    "necrotic": (1,),
    "edema": (2,),
    "cavity": (4,),
}
# BraTS 2021 / 2020, for reference -- note 4 not 3 for enhancing, and no cavity.
BRATS2021 = {
    "enhancing": (4,),
    "necrotic": (1,),
    "edema": (2,),
    "cavity": (),
}
ENCODINGS = {"brats2024_ptg": BRATS2024_PTG, "brats2021": BRATS2021}


def _ball(radius_vox):
    r = int(np.ceil(radius_vox))
    z, y, x = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (x * x + y * y + z * z) <= radius_vox ** 2


def erode_for_placement(region, radius_vox):
    """Voxels where a sphere of `radius_vox` fits entirely inside `region`.

    A stereotactic biopsy is taken from within a tissue, not from its boundary,
    and a seed straddling two classes would be mislabelled supervision. Erosion
    enforces that; where it empties a region, the case is skipped rather than
    having a boundary point substituted.
    """
    if not region.any():
        return region
    return ndimage.binary_erosion(region, structure=_ball(radius_vox))


def paint_sphere(vol, centre, radius_vox, code):
    b = _ball(radius_vox)
    r = (np.array(b.shape) - 1) // 2
    lo = np.maximum(np.array(centre) - r, 0)
    hi = np.minimum(np.array(centre) + r + 1, vol.shape)
    bl = lo - (np.array(centre) - r)
    bh = b.shape - ((np.array(centre) + r + 1) - hi)
    sl = tuple(slice(a, c) for a, c in zip(lo, hi))
    vol[sl][b[tuple(slice(a, c) for a, c in zip(bl, bh))]] = code


def paint_cube(vol, centre, half_vox, code):
    lo = np.maximum(np.array(centre) - half_vox, 0)
    hi = np.minimum(np.array(centre) + half_vox + 1, vol.shape)
    vol[tuple(slice(a, b) for a, b in zip(lo, hi))] = code


def hemispheres(brain, tumour):
    """(ipsilateral, contralateral) split.

    Midline from the brain-mask centroid along the L-R axis, lesion side from
    the tumour centroid -- the same construction full_sweep_report.py used on
    sub-01, so the contralateral-leakage numbers are computed identically on
    both datasets and can sit in one table.
    """
    mid = float(np.where(brain)[0].mean())
    tum_i = float(np.where(tumour)[0].mean()) if tumour.any() else mid
    ii = np.broadcast_to(np.arange(brain.shape[0])[:, None, None], brain.shape)
    ipsi = ((ii > mid) if tum_i > mid else (ii < mid)) & brain
    return ipsi, brain & ~ipsi


def _pick(rng, mask, n=1):
    idx = np.argwhere(mask)
    if len(idx) < n:
        return None
    sel = rng.choice(len(idx), size=n, replace=False)
    return [tuple(int(v) for v in idx[s]) for s in sel]


def simulate(seg, brain, zooms, encoding, rng, sparse=True):
    """Build a seed volume for one case.

    Returns (seeds, record). `seeds` uses BIOPSY_CODE / MRS_CODE values so that
    bts.segment_rw consumes it unchanged. `record` documents every placement and
    every reason a case was rejected.
    """
    enc = ENCODINGS[encoding] if isinstance(encoding, str) else encoding
    vox = float(np.mean(zooms[:3]))
    r_vox = SPHERE_RADIUS_MM / vox
    half_vox = int(round(MRS_CUBE_MM / 2.0 / vox))

    enhancing = np.isin(seg, enc["enhancing"])
    necrotic = np.isin(seg, enc["necrotic"])
    edema = np.isin(seg, enc["edema"])
    cavity = np.isin(seg, enc["cavity"]) if enc["cavity"] else np.zeros_like(enhancing)
    tumour = enhancing | necrotic | edema

    # Healthy = brain, minus anything labelled, minus the resection cavity, and
    # minus a margin around the lesion so "normal" is not adjacent to tumour.
    lesion_dil = ndimage.binary_dilation(tumour | cavity, structure=_ball(5 / vox))
    healthy = brain & ~lesion_dil

    ipsi, contra = hemispheres(brain, tumour)
    rec = {"placed": {}, "skipped": [], "counts_mL": {}}
    vox_ml = float(np.prod(zooms[:3])) / 1000
    for nm, m in (("enhancing", enhancing), ("necrotic", necrotic),
                  ("edema", edema), ("cavity", cavity), ("healthy", healthy)):
        rec["counts_mL"][nm] = round(float(m.sum()) * vox_ml, 2)

    seeds = np.zeros(seg.shape, np.int32)

    if not sparse:
        # Condition B -- dense oracle. Not sub-01's regime; the upper bound for
        # the algorithm when supervision is not the limiting factor.
        fg = erode_for_placement(tumour, max(r_vox, 2))
        bg = erode_for_placement(healthy, max(r_vox, 2))
        if not fg.any() or not bg.any():
            rec["skipped"].append("dense: eroded foreground or background empty")
            return None, rec
        seeds[fg] = BIOPSY_CODE["tumor_core"]
        seeds[bg] = BIOPSY_CODE["normal"]
        rec["placed"]["dense_fg_mL"] = round(float(fg.sum()) * vox_ml, 2)
        rec["placed"]["dense_bg_mL"] = round(float(bg.sum()) * vox_ml, 2)
        return seeds, rec

    # ---- Condition A: sub-01's sparse regime ----------------------------
    need = [("tumor_core", enhancing, 1), ("necrosis", necrotic, 1),
            ("infiltrative_edema", edema, 2), ("reactive_edema", edema, 1)]
    # Both edema classes draw from the same pool; place them together so the
    # three points cannot collide.
    edema_ok = erode_for_placement(edema, r_vox)
    pools = {"tumor_core": erode_for_placement(enhancing, r_vox),
             "necrosis": erode_for_placement(necrotic, r_vox),
             "edema": edema_ok}

    for nm, _reg, k in need:
        pool = pools["edema"] if "edema" in nm else pools[nm]
        if pool.sum() < k:
            rec["skipped"].append(
                f"{nm}: needs {k} point(s) but the region has "
                f"{int(pool.sum())} voxel(s) left after {SPHERE_RADIUS_MM} mm erosion")
    if rec["skipped"]:
        return None, rec

    edema_pts = _pick(rng, edema_ok, 3)
    if edema_pts is None:
        rec["skipped"].append("edema: could not draw 3 distinct points")
        return None, rec

    healthy_contra = erode_for_placement(healthy & contra, r_vox)
    if not healthy_contra.any():
        rec["skipped"].append("normal: no contralateral healthy tissue survives erosion")
        return None, rec

    placements = [
        ("tumor_core", _pick(rng, pools["tumor_core"])[0], BIOPSY_CODE["tumor_core"]),
        ("necrosis", _pick(rng, pools["necrosis"])[0], BIOPSY_CODE["necrosis"]),
        ("infiltrative_edema_a", edema_pts[0], BIOPSY_CODE["infiltrative_edema"]),
        ("infiltrative_edema_b", edema_pts[1], BIOPSY_CODE["infiltrative_edema"]),
        ("reactive_edema", edema_pts[2], BIOPSY_CODE["reactive_edema"]),
        ("normal", _pick(rng, healthy_contra)[0], BIOPSY_CODE["normal"]),
    ]
    for nm, ctr, code in placements:
        paint_sphere(seeds, ctr, r_vox, code)
        rec["placed"][nm] = list(ctr)

    # MRS boxes: one edema, two healthy with at least one contralateral.
    cube_edema = erode_for_placement(edema, half_vox)
    cube_h_contra = erode_for_placement(healthy & contra, half_vox)
    cube_h_any = erode_for_placement(healthy, half_vox)
    if not cube_edema.any():
        rec["skipped"].append(f"MRS edema box: no edema survives {MRS_CUBE_MM} mm erosion")
    if not cube_h_contra.any():
        rec["skipped"].append("MRS normal box: no contralateral healthy tissue "
                              f"survives {MRS_CUBE_MM} mm erosion")
    if rec["skipped"]:
        return None, rec

    mrs = np.zeros(seg.shape, np.int32)
    ctr = _pick(rng, cube_edema)[0]
    paint_cube(mrs, ctr, half_vox, MRS_CODE["edema"])
    rec["placed"]["mrs_edema"] = list(ctr)

    ctr = _pick(rng, cube_h_contra)[0]
    paint_cube(mrs, ctr, half_vox, MRS_CODE["normal"])
    rec["placed"]["mrs_normal_contra"] = list(ctr)

    second = cube_h_any.copy()
    # keep the second box away from the first
    paint_cube_mask = np.zeros(seg.shape, bool)
    paint_cube(paint_cube_mask, ctr, half_vox * 3, True)
    second &= ~paint_cube_mask
    pick2 = _pick(rng, second)
    if pick2 is not None:
        paint_cube(mrs, pick2[0], half_vox, MRS_CODE["normal"])
        rec["placed"]["mrs_normal_2"] = list(pick2[0])
    else:
        rec["placed"]["mrs_normal_2"] = None      # sub-01 has 2; record the shortfall

    return (seeds, mrs), rec


def brain_mask_from(mod_paths):
    """BraTS is skull-stripped; the brain is the nonzero support.

    Taken as the union over modalities -- individual volumes contain scattered
    exact zeros inside the brain, so any single one under-covers it.
    """
    m = None
    for p in mod_paths:
        v = nib.load(p).get_fdata() > 0
        m = v if m is None else (m | v)
    return ndimage.binary_fill_holes(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--encoding", default="brats2024_ptg", choices=list(ENCODINGS))
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--dense", action="store_true", help="condition B oracle seeds")
    a = ap.parse_args()

    case = os.path.basename(a.case_dir.rstrip("/"))
    seg_img = nib.load(os.path.join(a.case_dir, f"{case}-seg.nii.gz"))
    seg = seg_img.get_fdata().astype(int)
    brain = brain_mask_from([os.path.join(a.case_dir, f"{case}-{m}.nii.gz")
                             for m in ("t1c", "t1n", "t2w", "t2f")])
    rng = np.random.default_rng(a.rng_seed)
    out, rec = simulate(seg, brain, seg_img.header.get_zooms(), a.encoding, rng,
                        sparse=not a.dense)
    rec["case"], rec["rng_seed"], rec["encoding"] = case, a.rng_seed, a.encoding
    os.makedirs(a.out_dir, exist_ok=True)
    if out is None:
        print(f"SKIP {case}: {rec['skipped']}")
    else:
        tag = "dense" if a.dense else f"sparse-r{a.rng_seed}"
        if a.dense:
            nib.save(nib.Nifti1Image(out.astype(np.int16), seg_img.affine),
                     os.path.join(a.out_dir, f"{case}_seeds-{tag}.nii.gz"))
        else:
            s, m = out
            nib.save(nib.Nifti1Image(s.astype(np.int16), seg_img.affine),
                     os.path.join(a.out_dir, f"{case}_seeds-{tag}.nii.gz"))
            nib.save(nib.Nifti1Image(m.astype(np.int16), seg_img.affine),
                     os.path.join(a.out_dir, f"{case}_mrs-{tag}.nii.gz"))
        print(f"OK   {case}: {rec['placed']}")
    with open(os.path.join(a.out_dir, f"{case}_seedlog.json"), "w") as fh:
        json.dump(rec, fh, indent=2)


if __name__ == "__main__":
    main()

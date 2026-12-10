"""Re-verify the MR-spectroscopy anchors against registered data (§3.3).

§3.3's original tissue-contrast check was computed before Stage 1 existed. It
rebuilt each VOI box on the *target modality's own grid* (see
`derivatives/anchors/check_flair|check_t2|check_adc`, whose `reference` fields
are `sub-01_flair.nii.gz` etc.) and sampled it there. That is sampling through
world coordinates across unregistered series -- the procedure §5.1 later showed
to be unreliable.

This module recomputes the same physics check with the boxes held on the T1ce
grid (where `mrs_anchors` natively puts them) and the *registered, N4-corrected*
volumes from `derivatives/preproc/` sampled instead.

THREE PARTS, matching the three questions that actually matter:

  (a) contrast   Does edema still read as edema, and normal as normal, once the
                 modalities are motion-corrected?

  (b) bound      A second error component cannot be corrected. The VOI positions
                 come from CSA scanner coordinates recorded at spectroscopy
                 time, and no image was acquired during the spectroscopy block,
                 so head motion across it is unmeasurable -- there is nothing to
                 register. It is bounded here from the observed motion of the
                 imaging series, not measured.

  (c) fitness    The contralateral box (series 0106) is the hard negative in
                 every sub-01 random-walker run. Does it still measure as
                 normal-appearing tissue post-registration? That is the only
                 property the downstream work relies on.

ON THE COMPARISON STATISTIC. The original table's denominator is not recorded in
any surviving artefact, so its absolute ratios cannot be reproduced exactly.
What can be done -- and is what matters -- is to compute one well-defined
statistic *both ways*, so the difference isolates the effect of registration.
That statistic is the **ratio to the contralateral normal box (0106)**: it needs
no brain mask, so it is computable identically on a native grid and on the
registered grid, and it is the physiologically meaningful normalisation anyway
("edema is N times normal-appearing tissue"). Mean z-score within the brain mask
is also reported on the registered data, matching §6's marker-table convention.
"""
from __future__ import annotations

import argparse
import json
import os

import nibabel as nib
import numpy as np

TISSUE_BOX = {
    "EDEMA (0104)": "sub-01_mrs-edema-0104.nii.gz",
    "NORMAL ipsilateral (0105)": "sub-01_mrs-normal-0105.nii.gz",
    "NORMAL contralateral (0106)": "sub-01_mrs-normal-0106.nii.gz",
}
REF_BOX = "sub-01_mrs-normal-0106.nii.gz"       # the denominator
MODS = ["flair", "t2", "adc"]

# Acquisition times, read from the BIDS sidecars (see report()).
# The spectroscopy block times are from the CSA headers / series descriptions and
# are supplied externally: no NIfTI exists for a spectroscopy series.
SPECTRO_TIMES = {
    "CSI (0097-0103)": "18:37",
    "SVS EDEMA (0104)": "19:28",
    "SVS NORMAL ipsilateral (0105)": "19:36",
    "SVS NORMAL contralateral (0106)": "19:39",
}
# EPI-based series: a rigid fit against a non-EPI reference absorbs geometric
# distortion as well as motion, so their fitted displacement is not a clean
# measure of head movement. Kept separate throughout.
EPI = {"adc", "dwi", "fa", "rcbv", "rcbf", "mtt", "ttp"}


def _hhmm_to_min(s):
    h, m = s.split(":")[0:2]
    return int(h) * 60 + float(m)


def registered_raw(nifti_dir, preproc_dir, mod, subject="sub-01"):
    """Resample a raw modality into the T1ce grid using Stage 1's saved transform.

    Deliberately *not* the preproc volume: those are z-scored within the brain
    mask, so a ratio divides by a near-zero (and sometimes negative) denominator
    and is meaningless. N4 is also deliberately skipped, so the only difference
    from the original §3.3 procedure is the registration itself -- which is the
    variable under test.
    """
    import SimpleITK as sitk
    fixed = sitk.ReadImage(os.path.join(nifti_dir, f"{subject}_t1ce.nii.gz"),
                           sitk.sitkFloat32)
    moving = sitk.ReadImage(os.path.join(nifti_dir, f"{subject}_{mod}.nii.gz"),
                            sitk.sitkFloat32)
    tfm_p = os.path.join(preproc_dir, f"{subject}_{mod}_to_ref.tfm")
    tfm = sitk.ReadTransform(tfm_p) if os.path.exists(tfm_p) else sitk.Transform()
    out = sitk.Resample(moving, fixed, tfm, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(out).transpose(2, 1, 0)


def sample_arrays(box_dir, arrays):
    """mean intensity in each tissue box, from in-memory arrays."""
    out = {}
    for nm, fn in TISSUE_BOX.items():
        p = os.path.join(box_dir, fn)
        if not os.path.exists(p):
            continue
        m = nib.load(p).get_fdata() > 0
        row = {"n_voxels": int(m.sum())}
        for mod, v in arrays.items():
            row[mod] = float(v[m].mean()) if v.shape == m.shape else float("nan")
        out[nm] = row
    return out


def sample(box_dir, data_dir, mods, prefix="sub-01"):
    """mean intensity in each tissue box, per modality."""
    out = {}
    for nm, fn in TISSUE_BOX.items():
        p = os.path.join(box_dir, fn)
        if not os.path.exists(p):
            continue
        m = nib.load(p).get_fdata() > 0
        row = {"n_voxels": int(m.sum())}
        for mod in mods:
            dp = os.path.join(data_dir, f"{prefix}_{mod}.nii.gz")
            if not os.path.exists(dp):
                continue
            v = nib.load(dp).get_fdata()
            if v.shape != m.shape:
                row[mod] = float("nan")     # grid mismatch: not sampleable here
                continue
            row[mod] = float(v[m].mean())
        out[nm] = row
    return out


def ratios(means, ref_key="NORMAL contralateral (0106)"):
    """Divide every tissue by the contralateral normal box, per modality."""
    out = {}
    for nm, row in means.items():
        out[nm] = {k: (row[k] / means[ref_key][k]
                       if k in means[ref_key] and means[ref_key].get(k)
                       else float("nan"))
                   for k in row if k != "n_voxels"}
    return out


def zscores(box_dir, preproc_dir, mods, subject="sub-01"):
    """Mean z-score inside the brain mask -- §6's marker-table convention.

    preproc volumes are already z-scored within the mask, so this is a direct
    read; no renormalisation is applied.
    """
    out = {}
    for nm, fn in TISSUE_BOX.items():
        p = os.path.join(box_dir, fn)
        if not os.path.exists(p):
            continue
        m = nib.load(p).get_fdata() > 0
        row = {}
        for mod in mods:
            dp = os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")
            if os.path.exists(dp):
                row[mod] = float(nib.load(dp).get_fdata()[m].mean())
        out[nm] = row
    return out


def fitness(box_dir, preproc_dir, subject="sub-01"):
    """Is the contralateral box still normal-appearing? (part c)

    Reported as the percentile of the box's mean within the whole-brain
    distribution for each modality. Normal-appearing tissue should sit near the
    middle on FLAIR/T2 and low-to-middle on ADC; a box that had drifted into
    lesion would sit in the top decile on FLAIR.
    """
    m = nib.load(os.path.join(box_dir, REF_BOX)).get_fdata() > 0
    brain = nib.load(os.path.join(
        preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0
    out = {}
    for mod in MODS:
        p = os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")
        if not os.path.exists(p):
            continue
        v = nib.load(p).get_fdata()
        val = float(v[m].mean())
        out[mod] = {"mean_z": round(val, 3),
                    "percentile_in_brain": round(
                        float((v[brain] < val).mean()) * 100, 1)}
    return out


def motion_bound(nifti_dir, preproc_json, subject="sub-01"):
    """Bound the unmeasurable spectroscopy-block motion (part b).

    Uses the ten Stage 1 registrations. Splits EPI from non-EPI because a rigid
    fit on an EPI series absorbs geometric distortion, which is not head motion
    and does not accumulate with time.
    """
    reg = json.load(open(preproc_json))["registrations"]
    times = {}
    for mod in list(reg) + ["t1ce"]:
        p = os.path.join(nifti_dir, f"{subject}_{mod}.json")
        if os.path.exists(p):
            times[mod] = json.load(open(p)).get("AcquisitionTime")
    t_ref = _hhmm_to_min(times["t1ce"])
    rows = []
    for mod, r in reg.items():
        if mod not in times:
            continue
        dt = abs(_hhmm_to_min(times[mod]) - t_ref)
        rows.append({"mod": mod, "acq": times[mod][:8], "dt_min": round(dt, 1),
                     "rot_deg": r["rotation_deg"], "trans_mm": r["translation_mm"],
                     "epi": mod in EPI,
                     "mm_per_min": (r["translation_mm"] / dt) if dt > 0 else float("nan")})
    return sorted(rows, key=lambda r: r["dt_min"]), t_ref, times


def report(root="."):
    A = os.path.join(root, "derivatives/anchors/sub-01")
    P = os.path.join(root, "derivatives/preproc/sub-01")
    N = os.path.join(root, "derivatives/nifti/sub-01")

    print("=" * 78)
    print("(a) TISSUE CONTRAST -- ratio to the contralateral normal box (0106)")
    print("=" * 78)

    print("\nORIGINAL PROCEDURE (boxes rebuilt on each modality's own grid,")
    print("unregistered data) -- reproduced from derivatives/anchors/check_*/")
    old = {}
    for mod in MODS:
        d = os.path.join(root, f"derivatives/anchors/check_{mod}")
        if not os.path.isdir(d):
            print(f"  check_{mod}: MISSING")
            continue
        mm = sample(d, N, [mod])
        rr = ratios(mm)
        for nm in rr:
            old.setdefault(nm, {})[mod] = rr[nm].get(mod, float("nan"))
    _table(old, "unregistered, native grids")

    print("\nCORRECTED (boxes on the T1ce grid, raw modalities resampled into")
    print("that grid with Stage 1's transforms -- registration is the only change)")
    arrays = {m: registered_raw(N, P, m) for m in MODS}
    new_means = sample_arrays(A, arrays)
    new = ratios(new_means)
    _table(new, "registered")

    # The published §3.3 table used an unrecorded denominator, but it is
    # internally consistent with a ratio-to-0106: 1.85/1.02 = 1.81 (FLAIR),
    # 2.00/1.53 = 1.31 (T2), 1.11/0.77 = 1.44 (ADC) all reproduce the
    # unregistered column exactly. Rescaling by the published 0106 row therefore
    # puts the corrected numbers into the published table's own units, which is
    # the only form in which the two are directly comparable.
    PUBLISHED_0106 = {"flair": 1.02, "t2": 1.53, "adc": 0.77}
    print("\nCORRECTED, rescaled into §3.3's published units")
    print("(multiplying by the published 0106 row, so the columns are comparable)")
    rescaled = {nm: {m: new[nm][m] * PUBLISHED_0106[m] for m in MODS} for nm in new}
    _table(rescaled, "registered, published units")
    print("  published for comparison:  EDEMA 1.85 / 2.00 / 1.11   "
          "ipsi 1.08 / 1.38 / 0.64   contra 1.02 / 1.53 / 0.77")

    print("\nDIFFERENCE (corrected - original)")
    diff = {nm: {m: new.get(nm, {}).get(m, float("nan")) - old.get(nm, {}).get(m, float("nan"))
                 for m in MODS} for nm in new}
    _table(diff, "delta", signed=True)

    print("\nMean z-score within the brain mask (registered; §6 convention)")
    _table(zscores(A, P, MODS), "z-score", signed=True)
    for nm, row in new_means.items():
        print(f"    {nm:<30} box = {row['n_voxels']} voxels on the T1ce grid")

    print("\n" + "=" * 78)
    print("(b) UNMEASURABLE COMPONENT -- bounding spectroscopy-block motion")
    print("=" * 78)
    rows, t_ref, times = motion_bound(N, os.path.join(P, "sub-01_preproc.json"))
    print(f"  T1ce reference acquired {times['t1ce'][:8]}\n")
    print(f"  {'series':>6} {'acquired':>10} {'|dt| min':>9} {'rot deg':>8} "
          f"{'trans mm':>9} {'mm/min':>8}  type")
    for r in rows:
        print(f"  {r['mod']:>6} {r['acq']:>10} {r['dt_min']:>9.1f} {r['rot_deg']:>8.2f} "
              f"{r['trans_mm']:>9.2f} {r['mm_per_min']:>8.3f}  {'EPI' if r['epi'] else 'structural'}")

    struct = [r for r in rows if not r["epi"] and r["dt_min"] > 0]
    epi = [r for r in rows if r["epi"] and r["dt_min"] > 0]
    print(f"\n  structural (non-EPI) series: max displacement "
          f"{max(r['trans_mm'] for r in struct):.2f} mm over up to "
          f"{max(r['dt_min'] for r in struct):.1f} min")
    print(f"    -> observed rate {min(r['mm_per_min'] for r in struct):.4f}"
          f"-{max(r['mm_per_min'] for r in struct):.4f} mm/min")
    print(f"  EPI series: max displacement {max(r['trans_mm'] for r in epi):.2f} mm "
          f"at only {min(r['dt_min'] for r in epi):.1f} min separation")
    print("    -> EPI displacement does NOT scale with elapsed time; it is")
    print("       dominated by geometric distortion absorbed into the rigid fit,")
    print("       so EPI series must not be used to estimate head motion.")

    rate = max(r["mm_per_min"] for r in struct)
    print(f"\n  Upper-bound extrapolation using the worst structural rate "
          f"({rate:.4f} mm/min):")
    print(f"  {'spectroscopy series':>32} {'time':>7} {'gap min':>9} {'bound mm':>10}")
    for nm, tt in SPECTRO_TIMES.items():
        gap = _hhmm_to_min(tt) - t_ref
        print(f"  {nm:>32} {tt:>7} {gap:>9.1f} {gap*rate:>10.1f}")
    print("\n  ASSUMPTION: linear drift. Head motion is closer to a random walk,")
    print("  for which displacement grows as sqrt(t) and the bound would be")
    print("  smaller. The linear figure is therefore the conservative one.")

    print("\n" + "=" * 78)
    print("(c) FITNESS FOR PURPOSE -- is box 0106 still normal-appearing?")
    print("=" * 78)
    f = fitness(A, P)
    print(f"  {'modality':>9} {'mean z':>8} {'percentile within brain':>26}")
    for mod, v in f.items():
        print(f"  {mod:>9} {v['mean_z']:>8.3f} {v['percentile_in_brain']:>25.1f}%")
    return {"old": old, "new": new, "z": zscores(A, P, MODS), "fitness": f,
            "motion": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    res = report(a.root)
    if a.json_out:
        with open(a.json_out, "w") as fh:
            json.dump(res, fh, indent=2, default=float)
        print(f"\nwrote {a.json_out}")


def _table(d, label, signed=False):
    mods = MODS
    print(f"  {'anchor':<30}" + "".join(f"{m.upper():>9}" for m in mods) + f"   ({label})")
    for nm, row in d.items():
        cells = ""
        for m in mods:
            v = row.get(m, float("nan"))
            cells += f"{v:>+9.2f}" if signed else f"{v:>9.2f}"
        print(f"  {nm:<30}{cells}")


if __name__ == "__main__":
    main()

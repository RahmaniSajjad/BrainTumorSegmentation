"""Quantify residual EPI distortion as the non-rigid correction still required.

Reviewer request (2026-08-09, point 7): "a point that visually looks close on
ADC/rCBV/FA is not by itself sufficient to establish accurate registration."

The question is how much *shape* error survives rigid registration. Rigid
transforms cannot change shape, so whatever remains is distortion (plus genuine
inter-sequence contrast differences, which is why a control is included).

Method. Fit a deformable (B-spline) registration **on top of** the already-rigid
result and report the magnitude of the displacement field inside the T1CE brain
mask. The deformation is **measured, never applied** — it answers "how far from
rigidly-alignable is this modality", which is the distortion magnitude.

Three properties make the result interpretable:

  * **Built-in control.** T1, T2 and FLAIR are non-EPI and share the reference's
    geometry, so their residual is the floor: interpolation, contrast difference
    and fitting noise. EPI residual above that floor is distortion.
  * **Axis decomposition.** EPI distortion acts predominantly along the
    phase-encode direction (A-P for axial EPI here). A residual dominated by one
    axis is evidence of distortion; an isotropic residual is evidence of noise.
  * **Anterior/posterior split**, since distortion is worst near the frontal
    sinus.

> **⚠ An earlier version of this module was wrong and its numbers must not be
> used.** It compared each modality's own thresholded "brain extent" against the
> reference mask. Thresholding returned the *head*, not the brain (2545–6060 mL
> against a ~1400 mL brain), so it actually ranked modalities by how much bright
> extracranial tissue each acquires — giving T1 a worse score than every EPI
> series, which is backwards. Same failure mode as the Otsu brain mask in
> PIPELINE.md §5.2.

Usage:
    python -m bts.epi_distortion derivatives/preproc/sub-01 \\
        derivatives/qc/distortion --subject sub-01
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk

from bts.orient import forward

ORIENT = "rot90+fliplr"
EPI = ["adc", "dwi", "fa", "rcbv", "rcbf", "ttp", "mtt"]
NON_EPI = ["t1", "t2", "flair"]
AXIS_NAMES = ("L-R", "A-P", "I-S")      # RAS


def residual_deformation(fixed_path, moving_path, mask_arr, grid=(6, 6, 6),
                         iterations=120):
    """Displacement field (mm, RAS-ordered array) still needed after the rigid fit."""
    fx = sitk.Cast(sitk.ReadImage(fixed_path), sitk.sitkFloat32)
    mv = sitk.Cast(sitk.ReadImage(moving_path), sitk.sitkFloat32)

    tx = sitk.BSplineTransformInitializer(fx, list(grid))
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=40)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.10, seed=42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5,
                           numberOfIterations=iterations)
    R.SetInitialTransform(tx, inPlace=False)
    R.SetShrinkFactorsPerLevel([4, 2])
    R.SetSmoothingSigmasPerLevel([2, 1])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    out = R.Execute(fx, mv)

    field = sitk.TransformToDisplacementField(
        out, sitk.sitkVectorFloat64, fx.GetSize(), fx.GetOrigin(),
        fx.GetSpacing(), fx.GetDirection())
    d = sitk.GetArrayFromImage(field)            # (z, y, x, 3) in LPS mm
    d = d.transpose(2, 1, 0, 3)                  # -> (x, y, z, 3)
    d[..., 0] *= -1                              # LPS -> RAS
    d[..., 1] *= -1
    return d


def run(preproc_dir, out_dir, subject, grid=6, iterations=120):
    os.makedirs(out_dir, exist_ok=True)
    ref = os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz")
    ref_img = nib.load(ref)
    brain = nib.load(os.path.join(preproc_dir,
                                  f"{subject}_brainmask.nii.gz")).get_fdata() > 0

    ys = np.where(brain.any(axis=(0, 2)))[0]
    mid = int(np.median(ys))
    ant = np.zeros_like(brain); ant[:, mid:, :] = True; ant &= brain
    post = np.zeros_like(brain); post[:, :mid, :] = True; post &= brain

    rows = []
    for mod in NON_EPI + EPI:
        p = os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")
        if not os.path.exists(p):
            continue
        d = residual_deformation(ref, p, brain, (grid,) * 3, iterations)
        mag = np.linalg.norm(d, axis=-1)
        per_axis = [float(np.abs(d[..., k])[brain].mean()) for k in range(3)]
        dominant = int(np.argmax(per_axis))
        aniso = per_axis[dominant] / max(np.mean(
            [a for i, a in enumerate(per_axis) if i != dominant]), 1e-6)

        rec = {
            "modality": mod, "is_epi": mod in EPI,
            "mean_mm": round(float(mag[brain].mean()), 2),
            "p95_mm": round(float(np.percentile(mag[brain], 95)), 2),
            "max_mm": round(float(mag[brain].max()), 2),
            "anterior_mean_mm": round(float(mag[ant].mean()), 2),
            "posterior_mean_mm": round(float(mag[post].mean()), 2),
            "per_axis_mean_mm": {AXIS_NAMES[k]: round(per_axis[k], 2) for k in range(3)},
            "dominant_axis": AXIS_NAMES[dominant],
            "anisotropy": round(float(aniso), 2),
        }
        rows.append(rec)
        print(f"  {mod:6s} {'EPI' if mod in EPI else '   '}  "
              f"mean={rec['mean_mm']:5.2f}mm  p95={rec['p95_mm']:5.2f}  "
              f"ant={rec['anterior_mean_mm']:5.2f}  post={rec['posterior_mean_mm']:5.2f}  "
              f"dominant={rec['dominant_axis']} (x{rec['anisotropy']:.2f})")
        _figure(mag, brain, ref_img.get_fdata(), mod, subject,
                os.path.join(out_dir, f"{subject}_distortion-{mod}.png"))

    floor = np.mean([r["mean_mm"] for r in rows if not r["is_epi"]]) if rows else 0.0
    epi = [r["mean_mm"] for r in rows if r["is_epi"]]
    print(f"\n  non-EPI floor (interpolation + contrast + fitting noise): {floor:.2f} mm")
    if epi:
        print(f"  EPI mean: {np.mean(epi):.2f} mm  -> excess over floor: "
              f"{np.mean(epi)-floor:+.2f} mm")

    with open(os.path.join(out_dir, f"{subject}_distortion.json"), "w") as f:
        json.dump({"subject": subject,
                   "method": "residual B-spline deformation after rigid registration, "
                             "measured not applied; magnitude within the T1CE brain mask",
                   "non_epi_floor_mm": round(float(floor), 2),
                   "grid": grid, "iterations": iterations,
                   "modalities": rows}, f, indent=2)
    return rows


def _figure(mag, brain, t1ce, mod, subject, out_png):
    zs = np.where(brain.any(axis=(0, 1)))[0]
    levels = np.percentile(zs, [25, 45, 65, 85]).astype(int)
    vmax = float(np.percentile(mag[brain], 99))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), facecolor="#0d0d0f")
    for ax, k in zip(axes, levels):
        base = forward(ORIENT)(t1ce[:, :, k])
        v = base[base != 0]
        lo, hi = (np.percentile(v, [1, 99]) if v.size else (0, 1))
        ax.imshow(base, cmap="gray", vmin=lo, vmax=hi)
        m = forward(ORIENT)(mag[:, :, k])
        b = forward(ORIENT)(brain[:, :, k])
        im = ax.imshow(np.where(b, m, np.nan), cmap="inferno", vmin=0, vmax=vmax,
                       alpha=0.65)
        ax.set_title(f"k={k}", color="#e8e8ea", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("residual deformation (mm)", color="#e8e8ea")
    cb.ax.tick_params(colors="#e8e8ea")
    fig.suptitle(f"{subject} — {mod.upper()}: non-rigid correction still required "
                 f"after rigid registration\nmeasured, not applied; "
                 f"compare against the non-EPI floor",
                 color="#e8e8ea", fontsize=12)
    fig.savefig(out_png, dpi=110, facecolor="#0d0d0f", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preproc_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--iterations", type=int, default=120)
    a = ap.parse_args()
    run(a.preproc_dir, a.out_dir, a.subject, a.grid, a.iterations)


if __name__ == "__main__":
    main()

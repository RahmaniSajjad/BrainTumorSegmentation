"""Which parts of a resampled FLAIR value came from acquired tissue, and which
from interpolation across the inter-slice gap.

Reviewer request (2026-08-09, point 4). FLAIR here is 2D: 5.0 mm slice thickness
at 6.25 mm spacing, so **1.25 mm of every 6.25 mm interval was never excited**.
Resampling to a 1 mm isotropic grid produces a value at every voxel regardless,
and nothing downstream distinguishes a voxel whose signal came from acquired
tissue from one interpolated across a gap.

Method. For each voxel of the reference grid, map back to native FLAIR slice
coordinates (inverse of the saved rigid transform, then the native FLAIR affine),
giving a continuous slice index. Slice centres sit at integer indices and each
excited slab spans +/- (thickness / 2) / spacing in those units — here
+/- 0.4. A voxel is *supported* if its native slice coordinate falls inside a
slab, and *interpolated* otherwise.

Per biopsy ROI this yields a *support fraction*: the proportion of the ROI whose
FLAIR value derives from genuinely acquired signal. A value of 1.0 means the ROI
sits entirely within excited slabs; 0.6 means 40% of it was reconstructed across
gaps.

The same computation applies to any 2D gapped acquisition; FLAIR is simply the
one that matters here, since FLAIR defines whole-tumour extent.

Usage:
    python -m bts.flair_support derivatives/nifti/sub-01 derivatives/preproc/sub-01 \\
        derivatives/report/sub-01 --subject sub-01 --markers derivatives/markers/sub-01
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np
import SimpleITK as sitk


def slab_half_width(thickness_mm: float, spacing_mm: float) -> float:
    """Half-width of an excited slab, in units of slice index."""
    return (thickness_mm / 2.0) / spacing_mm


def support_mask(reference_nii, native_nii, tfm_path, thickness_mm, spacing_mm):
    """Boolean mask on the reference grid: True where FLAIR signal was acquired."""
    ref = nib.load(reference_nii)
    nat = nib.load(native_nii)
    shape = ref.shape[:3]

    # reference voxel -> reference world (RAS)
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    vox = np.stack([ii, jj, kk, np.ones_like(ii)], -1).astype(np.float32)
    world = vox.reshape(-1, 4) @ ref.affine.T

    # reference world -> native world, via the inverse of the fitted transform.
    # SimpleITK transforms map FIXED -> MOVING, i.e. reference -> native, which
    # is the direction needed here; no inversion required.
    tf = sitk.ReadTransform(tfm_path)
    lps = world[:, :3] * np.array([-1.0, -1.0, 1.0])          # RAS -> LPS
    moved = np.array([tf.TransformPoint(tuple(float(v) for v in p)) for p in lps],
                     dtype=np.float32)
    moved_ras = moved * np.array([-1.0, -1.0, 1.0])            # LPS -> RAS

    # native world -> native continuous voxel index
    inv = np.linalg.inv(nat.affine)
    nat_vox = np.c_[moved_ras, np.ones(len(moved_ras))] @ inv.T
    k = nat_vox[:, 2]

    half = slab_half_width(thickness_mm, spacing_mm)
    dist = np.abs(k - np.round(k))                  # distance to nearest slice centre
    inside_fov = (k >= -0.5) & (k <= nat.shape[2] - 0.5)
    return ((dist <= half) & inside_fov).reshape(shape), half


def run(nifti_dir, preproc_dir, out_dir, subject, markers_dir=None,
        modality="flair", thickness=5.0, spacing=6.25):
    os.makedirs(out_dir, exist_ok=True)
    ref = os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz")
    nat = os.path.join(nifti_dir, f"{subject}_{modality}.nii.gz")
    tfm = os.path.join(preproc_dir, f"{subject}_{modality}_to_ref.tfm")
    for p in (ref, nat, tfm):
        if not os.path.exists(p):
            raise SystemExit(f"missing: {p}")

    mask, half = support_mask(ref, nat, tfm, thickness, spacing)
    ref_img = nib.load(ref)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref_img.affine, ref_img.header),
             os.path.join(out_dir, f"{subject}_{modality}-support.nii.gz"))

    brain = nib.load(os.path.join(preproc_dir,
                                  f"{subject}_brainmask.nii.gz")).get_fdata() > 0
    frac_brain = float(mask[brain].mean())
    print(f"{modality.upper()}: {thickness} mm slices at {spacing} mm spacing")
    print(f"  duty cycle {thickness/spacing:.1%}  (slab half-width {half:.2f} slice units)")
    print(f"  support fraction over the brain: {frac_brain:.3f}\n")

    rows = []
    if markers_dir:
        meta = json.load(open(os.path.join(markers_dir,
                                           f"{subject}_biopsy-labels.json")))
        print(f"  {'marker':<24}{'support fraction':>18}")
        for m in meta["markers"]:
            p = os.path.join(markers_dir,
                             f"{subject}_biopsy-{m['id']}-{m['label']}.nii.gz")
            if not os.path.exists(p):
                continue
            roi = nib.load(p).get_fdata() > 0
            f = float(mask[roi].mean())
            rows.append({"marker_id": m["id"], "label": m["label"],
                         "support_fraction": round(f, 3),
                         "roi_voxels": int(roi.sum())})
            print(f"  {m['id']+':'+m['label']:<24}{f:>18.3f}")

    doc = {"subject": subject, "modality": modality,
           "slice_thickness_mm": thickness, "slice_spacing_mm": spacing,
           "duty_cycle": round(thickness / spacing, 4),
           "note": "support_fraction = proportion of the ROI whose value derives "
                   "from acquired signal rather than interpolation across the "
                   "inter-slice gap",
           "support_fraction_brain": round(frac_brain, 4),
           "markers": rows}
    with open(os.path.join(out_dir, f"{subject}_{modality}-support.json"), "w") as f:
        json.dump(doc, f, indent=2)
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nifti_dir")
    ap.add_argument("preproc_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--markers", default=None)
    ap.add_argument("--modality", default="flair")
    ap.add_argument("--thickness", type=float, default=5.0)
    ap.add_argument("--spacing", type=float, default=6.25)
    a = ap.parse_args()
    run(a.nifti_dir, a.preproc_dir, a.out_dir, a.subject, a.markers,
        a.modality, a.thickness, a.spacing)


if __name__ == "__main__":
    main()

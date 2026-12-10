"""Verify the DICOM InstanceNumber -> NIfTI slice-index relationship rigorously.

Reviewer concern (2026-08-09): a relationship such as `IMA 132 -> k = 131` must
not be accepted because the numbers happen to sit one apart. DICOM ordering,
image orientation, NIfTI conversion and reorientation can all break it.

This does not use slice numbering at all. For every DICOM instance it computes
the physical centre of the slice from `ImagePositionPatient` and
`ImageOrientationPatient`:

    centre_LPS = IPP
                 + (Columns-1)/2 * PixelSpacing[1] * row_dir
                 + (Rows-1)/2    * PixelSpacing[0] * col_dir

converts to RAS, and finds the NIfTI slice index whose physical centre is
nearest, computed from the NIfTI affine. The mapping is then read off the
matched pairs and the residual distance is reported, so the claim rests on
geometry rather than on index arithmetic.

Usage:
    python -m bts.verify_slice_mapping <dicom_series_dir> <nifti.nii.gz>
"""
from __future__ import annotations

import argparse
import glob
import os

import nibabel as nib
import numpy as np
import pydicom


def dicom_slice_centres(series_dir: str) -> dict[int, np.ndarray]:
    """InstanceNumber -> physical centre of that slice, in RAS mm."""
    files = sorted(glob.glob(os.path.join(series_dir, "*.IMA")) +
                   glob.glob(os.path.join(series_dir, "*.dcm")))
    out = {}
    for f in files:
        ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        ipp = np.array([float(x) for x in ds.ImagePositionPatient])
        iop = np.array([float(x) for x in ds.ImageOrientationPatient])
        row_dir, col_dir = iop[:3], iop[3:]
        dy, dx = [float(v) for v in ds.PixelSpacing]      # [row, column] spacing
        centre_lps = (ipp
                      + (int(ds.Columns) - 1) / 2.0 * dx * row_dir
                      + (int(ds.Rows) - 1) / 2.0 * dy * col_dir)
        out[int(ds.InstanceNumber)] = np.array([-centre_lps[0], -centre_lps[1],
                                                centre_lps[2]])   # LPS -> RAS
    return out


def nifti_slice_centres(img) -> np.ndarray:
    """Physical centre of every slice along the 3rd axis, in RAS mm."""
    nx, ny, nz = img.shape[:3]
    ijk = np.stack([np.full(nz, (nx - 1) / 2.0),
                    np.full(nz, (ny - 1) / 2.0),
                    np.arange(nz, dtype=float),
                    np.ones(nz)], axis=0)
    return (img.affine @ ijk).T[:, :3]


def verify(series_dir: str, nifti_path: str) -> dict:
    dcm = dicom_slice_centres(series_dir)
    img = nib.load(nifti_path)
    nii = nifti_slice_centres(img)

    rows, residuals = [], []
    for inst in sorted(dcm):
        d = np.linalg.norm(nii - dcm[inst], axis=1)
        k = int(np.argmin(d))
        rows.append((inst, k, float(d[k])))
        residuals.append(float(d[k]))

    offsets = {inst - k for inst, k, _ in rows}
    ks = [k for _, k, _ in rows]
    bijective = len(set(ks)) == len(ks)
    residuals = np.array(residuals)

    print(f"DICOM instances: {len(dcm)}   NIfTI slices: {img.shape[2]}")
    print(f"NIfTI axcodes:   {nib.aff2axcodes(img.affine)}")
    print(f"slice spacing:   {np.linalg.norm(nii[1]-nii[0]):.4f} mm\n")
    print(f"residual centre-to-centre distance: max {residuals.max():.4f} mm, "
          f"median {np.median(residuals):.4f} mm")
    print(f"one-to-one (no NIfTI slice claimed twice): {bijective}")
    print(f"distinct values of (InstanceNumber - k): {sorted(offsets)}")

    if len(offsets) == 1:
        off = offsets.pop()
        print(f"\n  => MAPPING IS EXACT AND CONSTANT:  k = IMA - {off}")
    else:
        print("\n  => MAPPING IS NOT A CONSTANT OFFSET — do not use index arithmetic")

    # Second, independent check: is the ordering preserved or reversed?
    z_dcm = [dcm[i][2] for i in sorted(dcm)]
    direction = "ascending" if z_dcm[-1] > z_dcm[0] else "descending"
    print(f"  DICOM z with increasing InstanceNumber: {direction} "
          f"({z_dcm[0]:.1f} -> {z_dcm[-1]:.1f} mm RAS)")
    print(f"  NIfTI z with increasing k:              "
          f"{'ascending' if nii[-1][2] > nii[0][2] else 'descending'} "
          f"({nii[0][2]:.1f} -> {nii[-1][2]:.1f} mm RAS)")

    return {"n_instances": len(dcm), "n_slices": int(img.shape[2]),
            "max_residual_mm": float(residuals.max()),
            "median_residual_mm": float(np.median(residuals)),
            "bijective": bool(bijective),
            "offsets": sorted(int(o) for o in offsets),
            "mapping": {int(i): int(k) for i, k, _ in rows}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("series_dir")
    ap.add_argument("nifti")
    ap.add_argument("--markers", default=None,
                    help="markers JSON; if given, checks each marker's IMA->k")
    a = ap.parse_args()
    res = verify(a.series_dir, a.nifti)
    if a.markers:
        import json
        m = json.load(open(a.markers))
        print("\nbiopsy markers:")
        ok = True
        for r in m["markers"]:
            derived = res["mapping"].get(r["ima"])
            match = derived == r["voxel"][2]
            ok &= match
            print(f"  marker {r['id']:<3} IMA {r['ima']:>4} -> geometry says k={derived:<4} "
                  f"recorded k={r['voxel'][2]:<4} {'OK' if match else 'MISMATCH'}")
        print(f"\n  all markers consistent with geometry: {ok}")


if __name__ == "__main__":
    main()

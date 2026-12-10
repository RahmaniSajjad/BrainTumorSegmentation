"""Stage 2c: turn clicked biopsy markers into weak-supervision labels.

Input is the JSON emitted by the click tool. Output is one sphere mask per
marker plus a combined multi-label volume on the T1ce grid, and a validation
table sampling every modality at each marker.

Markers are written as small spheres, not single voxels. The position comes from
a pen mark on a photographed film print, so it carries a few millimetres of
uncertainty; a single hard voxel would overstate what is actually known. The
radius should be set to roughly that uncertainty.

Cross-modality sampling goes through world coordinates rather than assuming a
shared voxel grid: all series share a FrameOfReferenceUID (same session), so
RAS positions are directly comparable even before registration. Residual
patient motion between sequences is the one caveat.

Usage:
    python -m bts.ingest_markers derivatives/click/sub-01_biopsy_markers.json \\
        derivatives/nifti/sub-01 derivatives/markers/sub-01 --subject sub-01
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np


def sphere_mask(shape, center_vox, radius_mm, affine) -> np.ndarray:
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    pad = np.ceil(radius_mm / zooms).astype(int) + 1
    c = np.asarray(center_vox, int)
    lo = np.maximum(c - pad, 0)
    hi = np.minimum(c + pad + 1, shape)
    m = np.zeros(shape, dtype=bool)
    if np.any(lo >= hi):
        return m
    gi, gj, gk = np.meshgrid(*[np.arange(lo[d], hi[d]) for d in range(3)], indexing="ij")
    vox = np.stack([gi, gj, gk, np.ones_like(gi)], -1).astype(float)
    world = vox @ affine.T
    cw = affine @ np.append(c, 1.0)
    d = np.linalg.norm(world[..., :3] - cw[:3], axis=-1)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = d <= radius_mm
    return m


def sample_modalities(nifti_dir: str, subject: str, world_ras, radius_mm=3.0) -> dict:
    """Mean value in a sphere around a world point, in every available modality."""
    out = {}
    for f in sorted(glob.glob(os.path.join(nifti_dir, f"{subject}_*.nii.gz"))):
        mod = os.path.basename(f)[len(subject) + 1:-len(".nii.gz")]
        if mod.startswith("mrs") or mod.startswith("markers"):
            continue
        img = nib.load(f)
        vol = img.get_fdata()
        if vol.ndim != 3:
            continue
        inv = np.linalg.inv(img.affine)
        v = inv @ np.append(world_ras, 1.0)
        c = np.round(v[:3]).astype(int)
        if np.any(c < 0) or np.any(c >= np.array(vol.shape)):
            out[mod] = None
            continue
        m = sphere_mask(vol.shape, c, radius_mm, img.affine)
        if m.sum() == 0:
            out[mod] = float(vol[tuple(c)])
        else:
            out[mod] = float(vol[m].mean())
    return out


def run(markers_json: str, nifti_dir: str, out_dir: str, subject: str,
        radius_mm: float = 3.0) -> dict:
    with open(markers_json) as fh:
        data = json.load(fh)
    ref_path = data.get("reference")
    if not os.path.isabs(ref_path):
        cand = os.path.join(nifti_dir, os.path.basename(ref_path))
        ref_path = cand if os.path.exists(cand) else ref_path
    ref = nib.load(ref_path)
    os.makedirs(out_dir, exist_ok=True)

    codes = data.get("label_codes", {})
    combined = np.zeros(ref.shape[:3], dtype=np.uint8)
    records = []

    for m in data["markers"]:
        vox = m["voxel"]
        world = (ref.affine @ np.append(vox, 1.0))[:3]
        mask = sphere_mask(ref.shape[:3], vox, radius_mm, ref.affine)
        code = codes.get(m["label"], 0)
        if code:
            combined[mask & (combined == 0)] = code
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref.affine, ref.header),
                 os.path.join(out_dir, f"{subject}_biopsy-{m['id']}-{m['label']}.nii.gz"))
        rec = {**m, "world_ras": [round(float(x), 2) for x in world],
               "n_voxels": int(mask.sum()), "radius_mm": radius_mm,
               "modalities": sample_modalities(nifti_dir, subject, world, radius_mm)}
        records.append(rec)

    nib.save(nib.Nifti1Image(combined, ref.affine, ref.header),
             os.path.join(out_dir, f"{subject}_biopsy-labels.nii.gz"))
    meta = {"subject": subject, "reference": os.path.basename(ref_path),
            "radius_mm": radius_mm, "label_codes": codes, "markers": records}
    with open(os.path.join(out_dir, f"{subject}_biopsy-labels.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def print_table(meta: dict):
    mods = [m for m in ("t1", "t1ce", "t2", "flair", "adc", "rcbv", "fa")
            if any(r["modalities"].get(m) is not None for r in meta["markers"])]
    print(f"\n{'marker':<22}{'voxel':<18}" + "".join(f"{m:>9}" for m in mods))
    print("-" * (40 + 9 * len(mods)))
    for r in meta["markers"]:
        name = f"{r['id']}:{r['label']}"
        vox = str(tuple(r["voxel"]))
        vals = "".join(f"{r['modalities'].get(m):9.0f}" if r["modalities"].get(m) is not None
                       else f"{'-':>9}" for m in mods)
        print(f"{name:<22}{vox:<18}{vals}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("markers_json")
    ap.add_argument("nifti_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--radius-mm", type=float, default=3.0)
    a = ap.parse_args()
    meta = run(a.markers_json, a.nifti_dir, a.out_dir, a.subject, a.radius_mm)
    print_table(meta)


if __name__ == "__main__":
    main()

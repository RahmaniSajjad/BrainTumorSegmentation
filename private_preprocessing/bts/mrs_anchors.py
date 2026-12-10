"""Stage 2a: turn MR-spectroscopy voxels into labelled weak-supervision masks.

Each SVS/CSI series carries its volume-of-interest geometry in the Siemens CSA
image header (VoiPosition / VoiOrientation / VoiThickness / VoiPhaseFoV /
VoiReadoutFoV / VoiInPlaneRotation), expressed in DICOM patient coordinates.
Because the spectroscopy shares a FrameOfReferenceUID with the structural scans,
these boxes drop straight into T1 space with no registration.

The operator names each voxel by the tissue it was placed on ("...EDEMA",
"...NORMAL"), which makes them free tissue labels: a positive region for
whole-tumour and, crucially, a guaranteed *background* region.

Usage:
    python -m bts.mrs_anchors <study_dir> <reference.nii.gz> <out_dir> --subject sub-01
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import nibabel as nib
import numpy as np
import pydicom
from nibabel.nicom import csareader

CSA_IMAGE_TAGS = [(0x0029, 0x1110), (0x0029, 0x1010)]

# Tissue keyword in SeriesDescription -> label. "water" is the unsuppressed
# reference acquisition; it marks a location but asserts no tissue class.
TISSUE_PATTERNS = [
    (r"\bEDEMA\b|\bOEDEMA\b", "edema"),
    (r"\bTUMOU?R\b|\bLESION\b|\bMASS\b", "tumor"),
    (r"\bNECRO", "necrosis"),
    (r"\bNORMAL\b|\bCONTRA", "normal"),
    (r"\bWATER\b", "water_ref"),
]


def parse_tissue(description: str) -> str:
    d = description.upper()
    for pat, label in TISSUE_PATTERNS:
        if re.search(pat, d):
            return label
    return "unknown"


def _csa_items(csa: dict, key: str):
    return csa.get("tags", {}).get(key, {}).get("items", [])


def read_voi(series_dir: str) -> dict | None:
    """Extract VOI geometry (DICOM patient/LPS coords, mm) from a spectroscopy series."""
    files = sorted(glob.glob(os.path.join(series_dir, "*.IMA")) +
                   glob.glob(os.path.join(series_dir, "*.dcm")))
    for f in files[:8]:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        except Exception:
            continue
        for tag in CSA_IMAGE_TAGS:
            if tag not in ds:
                continue
            try:
                csa = csareader.read(ds[tag].value)
            except Exception:
                continue
            pos = _csa_items(csa, "VoiPosition")
            if not pos or len(pos) < 3:
                continue
            iop = _csa_items(csa, "ImageOrientationPatient")
            return {
                "series_dir": os.path.basename(series_dir),
                "description": str(getattr(ds, "SeriesDescription", "")),
                "series_number": int(getattr(ds, "SeriesNumber", -1) or -1),
                "frame_of_reference": str(getattr(ds, "FrameOfReferenceUID", "") or ""),
                "position_lps": [float(x) for x in pos[:3]],
                "normal_lps": [float(x) for x in (_csa_items(csa, "VoiOrientation") or [0, 0, 1])[:3]],
                "iop": [float(x) for x in iop[:6]] if len(iop) >= 6 else None,
                "thickness": float((_csa_items(csa, "VoiThickness") or [15.0])[0]),
                "phase_fov": float((_csa_items(csa, "VoiPhaseFoV") or [15.0])[0]),
                "readout_fov": float((_csa_items(csa, "VoiReadoutFoV") or [15.0])[0]),
                "in_plane_rotation": float((_csa_items(csa, "VoiInPlaneRotation") or [0.0])[0]),
            }
    return None


def voi_axes(voi: dict) -> np.ndarray:
    """Orthonormal box axes (rows: readout, phase, normal) in LPS."""
    n = np.array(voi["normal_lps"], float)
    n /= np.linalg.norm(n)

    if voi["iop"]:
        e1 = np.array(voi["iop"][:3], float)
        e2 = np.array(voi["iop"][3:], float)
    else:  # fall back to an arbitrary frame orthogonal to the normal
        tmp = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(tmp, n)
        e2 = np.cross(n, e1)

    # Re-orthogonalise against the authoritative normal.
    e1 = e1 - np.dot(e1, n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    e2 /= np.linalg.norm(e2)

    theta = voi["in_plane_rotation"]
    if theta:
        c, s = np.cos(theta), np.sin(theta)
        e1, e2 = c * e1 + s * e2, -s * e1 + c * e2
    return np.vstack([e1, e2, n])


def lps_to_ras(p) -> np.ndarray:
    """DICOM patient coords (LPS) -> NIfTI world coords (RAS)."""
    p = np.asarray(p, float)
    return np.array([-p[0], -p[1], p[2]])


def voi_mask(voi: dict, ref_img: nib.Nifti1Image, shrink: float = 1.0) -> np.ndarray:
    """Boolean mask of the VOI box on the reference grid.

    shrink < 1 erodes the box, useful because a spectroscopy voxel is a nominal
    box with imperfect localisation; a slightly shrunk core is a safer label.
    """
    affine = ref_img.affine
    shape = ref_img.shape[:3]

    axes = voi_axes(voi)                       # LPS
    axes_ras = axes * np.array([-1.0, -1.0, 1.0])   # flip x,y components -> RAS
    center = lps_to_ras(voi["position_lps"])
    half = 0.5 * shrink * np.array([voi["readout_fov"], voi["phase_fov"], voi["thickness"]])

    # Only evaluate voxels inside the box's bounding sphere, not the whole volume.
    inv = np.linalg.inv(affine)
    radius = float(np.linalg.norm(half))
    c_vox = inv @ np.append(center, 1.0)
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    pad = np.ceil(radius / zooms).astype(int) + 1
    lo = np.maximum(np.floor(c_vox[:3]).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(c_vox[:3]).astype(int) + pad + 1, shape)

    mask = np.zeros(shape, dtype=bool)
    if np.any(lo >= hi):
        return mask

    gi, gj, gk = np.meshgrid(*[np.arange(lo[d], hi[d]) for d in range(3)], indexing="ij")
    vox = np.stack([gi, gj, gk, np.ones_like(gi)], axis=-1).astype(float)
    world = vox @ affine.T                     # -> RAS mm
    rel = world[..., :3] - center
    proj = np.abs(rel @ axes_ras.T)            # distance along each box axis
    inside = np.all(proj <= half, axis=-1)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = inside
    return mask


def find_spectro_series(study_dir: str) -> list[str]:
    out = []
    for name in sorted(os.listdir(study_dir)):
        p = os.path.join(study_dir, name)
        if os.path.isdir(p) and re.match(r"^(SVS|CSI)", name, re.I):
            out.append(p)
    return out


def extract(study_dir: str, reference: str, out_dir: str, subject: str, shrink: float = 1.0) -> dict:
    ref = nib.load(reference)
    os.makedirs(out_dir, exist_ok=True)

    anchors = []
    for sdir in find_spectro_series(study_dir):
        voi = read_voi(sdir)
        if voi is None:
            print(f"  {os.path.basename(sdir):34s} no VOI geometry, skipped")
            continue
        voi["tissue"] = parse_tissue(voi["description"])
        voi["is_csi"] = os.path.basename(sdir).upper().startswith("CSI")
        voi["center_ras"] = lps_to_ras(voi["position_lps"]).tolist()
        inv = np.linalg.inv(ref.affine)
        voi["center_voxel"] = (inv @ np.append(voi["center_ras"], 1.0))[:3].round(2).tolist()
        m = voi_mask(voi, ref, shrink=shrink)
        voi["n_voxels"] = int(m.sum())
        voi["frame_matches_reference"] = None
        anchors.append((voi, m))
        print(f"  {voi['description']:26s} tissue={voi['tissue']:9s} "
              f"center_vox={[round(x) for x in voi['center_voxel']]} n={voi['n_voxels']}")

    # One multi-label volume: 1=tumor, 2=edema, 3=necrosis, 4=normal, 5=water_ref, 6=CSI slab
    codes = {"tumor": 1, "edema": 2, "necrosis": 3, "normal": 4, "water_ref": 5, "unknown": 0}
    label = np.zeros(ref.shape[:3], dtype=np.uint8)
    for voi, m in anchors:
        code = 6 if voi["is_csi"] else codes.get(voi["tissue"], 0)
        if code:
            label[m & (label == 0)] = code
    nib.save(nib.Nifti1Image(label, ref.affine, ref.header),
             os.path.join(out_dir, f"{subject}_mrs-anchors.nii.gz"))

    # Individual masks keep each anchor usable on its own.
    for voi, m in anchors:
        tag = f"{voi['tissue']}-{voi['series_number']:04d}"
        nib.save(nib.Nifti1Image(m.astype(np.uint8), ref.affine, ref.header),
                 os.path.join(out_dir, f"{subject}_mrs-{tag}.nii.gz"))

    meta = {
        "subject": subject,
        "reference": os.path.basename(reference),
        "label_codes": {**codes, "csi_slab": 6},
        "anchors": [v for v, _ in anchors],
    }
    with open(os.path.join(out_dir, f"{subject}_mrs-anchors.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study_dir")
    ap.add_argument("reference", help="NIfTI defining the target grid (usually the T1ce)")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--shrink", type=float, default=1.0)
    a = ap.parse_args()
    extract(a.study_dir, a.reference, a.out_dir, a.subject, a.shrink)


if __name__ == "__main__":
    main()

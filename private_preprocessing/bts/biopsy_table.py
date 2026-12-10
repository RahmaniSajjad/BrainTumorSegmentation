"""Reviewer-facing biopsy point table, and the ROI sensitivity structure.

Written to answer a clinical reviewer's requests (2026-08-09):

  * points 2 & 4 — one table per case carrying marker id, original IMA number,
    reconstructed T1CE slice, T1CE voxel index, **and physical coordinate in mm**,
    plus the original pathology label. Voxel indices are not comparable across
    modalities with different matrices and orientations; physical coordinates are.
  * points 2 & 3 — `original_pathology_label` and `analysis_class` kept as
    **separate** fields. The original label is never merged, renamed or
    reinterpreted. `analysis_class` is deliberately left **unassigned**: mapping
    pathology designations onto analytical classes (e.g. active tumour /
    infiltrative edema / normal) is a study-design decision, not an image
    registration one, and must be made systematically later.
  * point 9 — the biopsy is a *location*, not a voxel. The centre coordinate is
    primary; ROI radius is a parameter, and `sample_radii` reports every
    modality at several radii so a sensitivity analysis can be done without
    re-deriving anything.

Both LPS and RAS are emitted. DICOM and the neuronavigation record use LPS;
NIfTI uses RAS. Quoting one while the reader assumes the other flips left-right.

Usage:
    python -m bts.biopsy_table derivatives/markers/sub-01/sub-01_biopsy-labels.json \\
        derivatives/nifti/sub-01/sub-01_t1ce.nii.gz derivatives/report/sub-01 \\
        --subject sub-01 [--preproc derivatives/preproc/sub-01]
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import nibabel as nib
import numpy as np

# Radii for the ROI sensitivity analysis. 0 = the centre voxel alone.
DEFAULT_RADII_MM = (0.0, 1.0, 2.0, 3.0, 5.0)

MODALITIES = ["t1", "t1ce", "t2", "flair", "adc", "dwi", "fa", "rcbv", "rcbf", "ttp", "mtt"]


def ras_to_lps(p):
    p = np.asarray(p, float)
    return np.array([-p[0], -p[1], p[2]])


def build_rows(markers_json: str, reference_nii: str) -> list[dict]:
    meta = json.load(open(markers_json))
    ref = nib.load(reference_nii)
    rows = []
    for m in meta["markers"]:
        i, j, k = m["voxel"]
        ras = (ref.affine @ np.array([i, j, k, 1.0]))[:3]
        rows.append({
            "marker_id": m["id"],
            "original_ima": m["ima"],
            "t1ce_slice_k": k,
            "t1ce_voxel_ijk": [int(i), int(j), int(k)],
            "t1ce_physical_ras_mm": [round(float(v), 2) for v in ras],
            "t1ce_physical_lps_mm": [round(float(v), 2) for v in ras_to_lps(ras)],
            # Reviewer point 3: preserved verbatim, never merged or renamed.
            "original_pathology_label": m["label"],
            # Reviewer point 2: deliberately unassigned at this stage.
            "analysis_class": None,
            "roi_centre_is_primary": True,
            "roi_radius_mm_used_for_masks": meta.get("radius_mm"),
        })
    return rows


def sample_radii(rows, preproc_dir, subject, radii=DEFAULT_RADII_MM) -> list[dict]:
    """Mean value of every available modality in a sphere of each radius.

    Sampling is done on the **preprocessed (registered) volumes**, all of which
    share the T1CE grid, so a single voxel index is valid across modalities. The
    physical coordinate is what makes that true and is carried in the table.
    """
    vols, affine, shape = {}, None, None
    for mod in MODALITIES:
        p = os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")
        if os.path.exists(p):
            img = nib.load(p)
            vols[mod] = img.get_fdata()
            affine, shape = img.affine, img.shape[:3]
    if not vols:
        return []

    zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    out = []
    for r in rows:
        c = np.array(r["t1ce_voxel_ijk"], int)
        rec = {"marker_id": r["marker_id"],
               "original_pathology_label": r["original_pathology_label"]}
        for rad in radii:
            if rad == 0:
                sel = tuple(c)
                vals = {m: float(v[sel]) for m, v in vols.items()}
                n = 1
            else:
                pad = np.ceil(rad / zooms).astype(int) + 1
                lo = np.maximum(c - pad, 0)
                hi = np.minimum(c + pad + 1, shape)
                gi, gj, gk = np.meshgrid(*[np.arange(lo[d], hi[d]) for d in range(3)],
                                         indexing="ij")
                vox = np.stack([gi, gj, gk, np.ones_like(gi)], -1).astype(float)
                world = vox @ affine.T
                cw = affine @ np.append(c, 1.0)
                inside = np.linalg.norm(world[..., :3] - cw[:3], axis=-1) <= rad
                mask = np.zeros(shape, bool)
                mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = inside
                n = int(mask.sum())
                vals = {m: float(v[mask].mean()) for m, v in vols.items()}
            rec[f"r{rad:g}mm"] = {"n_voxels": n, **{k: round(x, 4) for k, x in vals.items()}}
        out.append(rec)
    return out


def write_markdown(rows, path, subject):
    with open(path, "w") as f:
        f.write(f"# {subject} — reconstructed biopsy coordinates\n\n")
        f.write("Reference space: **post-contrast T1 (T1CE), native acquisition grid**.\n"
                "All other modalities are registered *to* this space; none is used to "
                "choose or adjust a biopsy location.\n\n")
        f.write("Coordinates are given in both conventions because they differ in sign: "
                "**RAS** is the NIfTI convention, **LPS** is the DICOM and "
                "neuronavigation convention.\n\n")
        f.write("| marker | original IMA | T1CE slice k | T1CE voxel (i,j,k) | "
                "physical RAS (mm) | physical LPS (mm) | original pathology label | analysis class |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['marker_id']} | {r['original_ima']} | {r['t1ce_slice_k']} | "
                    f"({', '.join(str(v) for v in r['t1ce_voxel_ijk'])}) | "
                    f"({', '.join(f'{v:.2f}' for v in r['t1ce_physical_ras_mm'])}) | "
                    f"({', '.join(f'{v:.2f}' for v in r['t1ce_physical_lps_mm'])}) | "
                    f"`{r['original_pathology_label']}` | "
                    f"{r['analysis_class'] or '*(unassigned)*'} |\n")
        f.write("\n**`analysis_class` is intentionally unassigned.** Mapping each original "
                "pathology designation onto an analytical class is a study-design "
                "decision to be made systematically across all cases, not during "
                "image registration.\n")


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["marker_id", "original_ima", "t1ce_slice_k", "i", "j", "k",
                    "ras_x_mm", "ras_y_mm", "ras_z_mm",
                    "lps_x_mm", "lps_y_mm", "lps_z_mm",
                    "original_pathology_label", "analysis_class"])
        for r in rows:
            w.writerow([r["marker_id"], r["original_ima"], r["t1ce_slice_k"],
                        *r["t1ce_voxel_ijk"], *r["t1ce_physical_ras_mm"],
                        *r["t1ce_physical_lps_mm"],
                        r["original_pathology_label"], r["analysis_class"] or ""])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("markers_json")
    ap.add_argument("reference_nii")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--preproc", default=None,
                    help="preprocessed dir; enables the ROI sensitivity sampling")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows = build_rows(a.markers_json, a.reference_nii)
    write_markdown(rows, os.path.join(a.out_dir, f"{a.subject}_biopsy-table.md"), a.subject)
    write_csv(rows, os.path.join(a.out_dir, f"{a.subject}_biopsy-table.csv"))

    doc = {"subject": a.subject,
           "reference_space": "post-contrast T1 (T1CE), native acquisition grid",
           "coordinate_note": "voxel indices are valid only on the T1CE grid; "
                              "physical coordinates are the portable form",
           "markers": rows}
    if a.preproc:
        doc["roi_sensitivity"] = sample_radii(rows, a.preproc, a.subject)
        doc["roi_radii_mm"] = list(DEFAULT_RADII_MM)
    with open(os.path.join(a.out_dir, f"{a.subject}_biopsy-table.json"), "w") as f:
        json.dump(doc, f, indent=2)

    for r in rows:
        print(f"  {r['marker_id']:<4} IMA {r['original_ima']:>4}  k={r['t1ce_slice_k']:<4} "
              f"vox {str(tuple(r['t1ce_voxel_ijk'])):<18} "
              f"RAS {str(tuple(r['t1ce_physical_ras_mm'])):<26} "
              f"{r['original_pathology_label']}")
    print(f"\nwrote 3 files to {a.out_dir}")


if __name__ == "__main__":
    main()

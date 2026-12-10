"""QC figure: MRS anchor boxes drawn on the modality they should be visible in.

Renders the axial slice through each anchor centre so the placement can be
eyeballed before the boxes are trusted as supervision.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

COLORS = {"edema": "#e8590c", "tumor": "#c92a2a", "necrosis": "#f59f00",
          "normal": "#2b8a3e", "water_ref": "#1971c2", "unknown": "#868e96"}


def draw_outline(ax, mask2d, color):
    """Vector contour of a 2D mask.

    Drawn with contour() rather than a rasterised 1-voxel border: on a 0.5 mm
    grid that border is sub-pixel at figure scale and gets resampled away.
    """
    if mask2d.sum() == 0:
        return
    ax.contour(mask2d.astype(float), levels=[0.5], colors=[color], linewidths=1.8)


def render(nifti_dir, anchor_dir, subject, out_png, modalities=("flair", "t2", "adc")):
    with open(os.path.join(anchor_dir, f"{subject}_mrs-anchors.json")) as fh:
        meta = json.load(fh)
    # Skip the CSI slab and the water references; the tissue-labelled voxels are the point.
    anchors = [a for a in meta["anchors"] if a["tissue"] in ("edema", "tumor", "necrosis", "normal")]
    if not anchors:
        print("no tissue-labelled anchors to draw")
        return

    ncol = len(anchors)
    nrow = len(modalities)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.4 * nrow), squeeze=False)

    for r, mod in enumerate(modalities):
        vol_path = os.path.join(nifti_dir, f"{subject}_{mod}.nii.gz")
        if not os.path.exists(vol_path):
            continue
        img = nib.load(vol_path)
        vol = img.get_fdata()
        lo, hi = np.percentile(vol[vol > 0], [1, 99.5])
        for c, a in enumerate(anchors):
            ax = axes[r][c]
            tag = f"{a['tissue']}-{a['series_number']:04d}"
            mpath = os.path.join(anchor_dir.replace("sub-01", f"check_{mod}") if False else "", "")
            # anchor masks for this modality live in a per-modality dir
            cand = os.path.join(os.path.dirname(anchor_dir), f"check_{mod}",
                                f"{subject}_mrs-{tag}.nii.gz")
            if not os.path.exists(cand):
                ax.axis("off"); continue
            m = nib.load(cand).get_fdata() > 0
            zs = np.where(m.any(axis=(0, 1)))[0]
            if len(zs) == 0:
                ax.axis("off"); continue
            z = int(zs[len(zs) // 2])
            sl = np.rot90(vol[:, :, z])
            ms = np.rot90(m[:, :, z])
            ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            draw_outline(ax, ms, COLORS[a["tissue"]])
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.02, 0.02, f"z={z}", transform=ax.transAxes, color="w", fontsize=8)
            if r == 0:
                ax.set_title(f"{a['tissue']}  (s{a['series_number']})",
                             color=COLORS[a["tissue"]], fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(mod.upper(), fontsize=11, fontweight="bold")

    fig.suptitle(f"{subject} — MR-spectroscopy anchors on the structural grid", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nifti_dir")
    ap.add_argument("anchor_dir")
    ap.add_argument("out_png")
    ap.add_argument("--subject", required=True)
    a = ap.parse_args()
    render(a.nifti_dir, a.anchor_dir, a.subject, a.out_png)


if __name__ == "__main__":
    main()

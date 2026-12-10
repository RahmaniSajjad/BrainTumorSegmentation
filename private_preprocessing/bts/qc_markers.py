"""QC figures for clicked biopsy markers.

Writes one PNG per marker (film panel, MRI slice, zoom, and the same location in
every modality) plus an overview sheet, so placement can be confirmed by eye
before the markers are used as supervision.

Display uses the detected film orientation so the MRI panels are directly
comparable to the film. Cross-modality panels are sampled through world
coordinates; until Stage 1 co-registration is done they carry inter-sequence
motion error and are indicative only.

Usage:
    python -m bts.qc_markers derivatives/markers/sub-01/sub-01_biopsy-labels.json \\
        derivatives/nifti/sub-01 config/sub-01_biopsy.json derivatives/qc/markers --subject sub-01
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
from PIL import Image

from bts.orient import forward

COLORS = {"tumor_core": "#ff4d4d", "necrosis": "#ffb000", "infiltrative_edema": "#ff7a2f",
          "reactive_edema": "#d264ff", "normal": "#3ddc84"}
MODS = ["t1", "t1ce", "flair", "t2", "adc", "rcbv", "fa"]
ZOOM = 34  # mm half-width of the zoom panels


def _win(a):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return 0, 1
    return np.percentile(v, [1, 99.5])


def _slice_at(img, world, orient):
    """Nearest slice of `img` to a world point, in display orientation, plus the
    marker's position within that displayed slice."""
    vol = img.get_fdata()
    inv = np.linalg.inv(img.affine)
    v = inv @ np.append(world, 1.0)
    i, j, k = [int(round(x)) for x in v[:3]]
    if not (0 <= k < vol.shape[2]):
        return None, None, None
    disp = forward(orient)(vol[:, :, k])
    # locate (i,j) in the displayed array by transforming an indicator
    ind = np.zeros(vol.shape[:2], bool)
    if 0 <= i < vol.shape[0] and 0 <= j < vol.shape[1]:
        ind[i, j] = True
    di = forward(orient)(ind)
    ys, xs = np.where(di)
    pos = (float(xs[0]), float(ys[0])) if len(xs) else None
    return disp, pos, k


def render(labels_json, nifti_dir, config, out_dir, subject, photo_root="."):
    with open(labels_json) as fh:
        meta = json.load(fh)
    with open(config) as fh:
        cfg = json.load(fh)
    orient = "rot90+fliplr"
    ori_path = os.path.join(os.path.dirname(os.path.dirname(labels_json)),
                            "..", "click", f"{subject}_orientation.json")
    ori_path = os.path.normpath(ori_path)
    if os.path.exists(ori_path):
        orient = json.load(open(ori_path))["orientation"]

    photo = Image.open(os.path.join(photo_root, cfg["photo"]))
    gx, gy = cfg["panel_grid"]["x"], cfg["panel_grid"]["y"]
    panel_of = {m["ima"]: m["panel"] for m in cfg["markers"]}

    imgs = {}
    for mod in MODS:
        p = os.path.join(nifti_dir, f"{subject}_{mod}.nii.gz")
        if os.path.exists(p):
            imgs[mod] = nib.load(p)

    os.makedirs(out_dir, exist_ok=True)
    ref = imgs["t1ce"]
    written = []

    for r in meta["markers"]:
        world = np.array(r["world_ras"], float)
        col = COLORS.get(r["label"], "#4dabf7")
        mods = [m for m in MODS if m in imgs]
        n = 3 + len(mods)
        ncol = 5
        nrow = int(np.ceil(n / ncol))
        fig, axgrid = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.7 * nrow))
        axes = np.atleast_1d(axgrid).ravel()
        for extra in axes[n:]:
            extra.axis("off")

        # 1. film panel with the click
        c, rr = panel_of[r["ima"]]
        ax = axes[0]
        ax.imshow(photo.crop((gx[c], gy[rr], gx[c + 1], gy[rr + 1])))
        if r.get("film_px"):
            fx, fy = r["film_px"]
            ax.plot(fx, fy, "o", ms=17, mfc="none", mec=col, mew=2.2)
            ax.plot(fx, fy, "+", ms=13, c=col, mew=1.6)
        ax.set_title(f"FILM  IMA {r['ima']}", fontsize=11, fontweight="bold")
        ax.axis("off")

        # 2. full MRI slice
        disp, pos, k = _slice_at(ref, world, orient)
        lo, hi = _win(disp)
        ax = axes[1]
        ax.imshow(disp, cmap="gray", vmin=lo, vmax=hi)
        if pos:
            ax.plot(*pos, "o", ms=17, mfc="none", mec=col, mew=2.2)
            ax.plot(*pos, "+", ms=13, c=col, mew=1.6)
        ax.set_title(f"T1ce  k={k}", fontsize=11, fontweight="bold")
        ax.axis("off")

        # 3. zoom on T1ce
        zoom_px = int(ZOOM / np.sqrt((ref.affine[:3, 0] ** 2).sum()))
        ax = axes[2]
        if pos:
            x0, y0 = int(pos[0]) - zoom_px, int(pos[1]) - zoom_px
            sub = disp[max(y0, 0):y0 + 2 * zoom_px, max(x0, 0):x0 + 2 * zoom_px]
            ax.imshow(sub, cmap="gray", vmin=lo, vmax=hi)
            ax.plot(pos[0] - max(x0, 0), pos[1] - max(y0, 0), "o", ms=22,
                    mfc="none", mec=col, mew=2.2)
        ax.set_title("T1ce zoom", fontsize=11)
        ax.axis("off")

        # 4..n modality zooms
        for a, mod in enumerate(mods):
            ax = axes[3 + a]
            d, p, kk = _slice_at(imgs[mod], world, orient)
            if d is None:
                ax.axis("off"); continue
            l2, h2 = _win(d)
            zp = int(ZOOM / max(np.sqrt((imgs[mod].affine[:3, 0] ** 2).sum()), 1e-6))
            if p:
                x0, y0 = int(p[0]) - zp, int(p[1]) - zp
                sub = d[max(y0, 0):y0 + 2 * zp, max(x0, 0):x0 + 2 * zp]
                ax.imshow(sub, cmap="gray", vmin=l2, vmax=h2)
                ax.plot(p[0] - max(x0, 0), p[1] - max(y0, 0), "o", ms=20,
                        mfc="none", mec=col, mew=2.0)
            val = r["modalities"].get(mod)
            ax.set_title(f"{mod.upper()}  {val:.0f}" if val is not None else mod.upper(),
                         fontsize=10)
            ax.axis("off")

        fig.suptitle(f"{subject}   marker {r['id']} — {r['label']}   "
                     f"voxel {tuple(r['voxel'])}   IMA {r['ima']}",
                     fontsize=13, fontweight="bold", color=col)
        fig.tight_layout()
        out = os.path.join(out_dir, f"{subject}_marker-{r['id']}-{r['label']}.png")
        fig.savefig(out, dpi=100, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(out)
        print("wrote", out)

    _overview(meta, ref, orient, out_dir, subject)
    return written


def _overview(meta, ref, orient, out_dir, subject):
    """All markers on their own T1ce slice, one row."""
    ms = meta["markers"]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.4 * len(ms), 4.2))
    for ax, r in zip(np.atleast_1d(axes), ms):
        world = np.array(r["world_ras"], float)
        disp, pos, k = _slice_at(ref, world, orient)
        lo, hi = _win(disp)
        col = COLORS.get(r["label"], "#4dabf7")
        ax.imshow(disp, cmap="gray", vmin=lo, vmax=hi)
        if pos:
            ax.plot(*pos, "o", ms=16, mfc="none", mec=col, mew=2.2)
        ax.set_title(f"{r['id']} · {r['label']}\nk={k}", fontsize=11, color=col,
                     fontweight="bold")
        ax.axis("off")
    fig.suptitle(f"{subject} — biopsy markers on T1ce", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(out_dir, f"{subject}_markers-overview.png")
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("labels_json")
    ap.add_argument("nifti_dir")
    ap.add_argument("config")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--photo-root", default=".")
    a = ap.parse_args()
    render(a.labels_json, a.nifti_dir, a.config, a.out_dir, a.subject, a.photo_root)


if __name__ == "__main__":
    main()

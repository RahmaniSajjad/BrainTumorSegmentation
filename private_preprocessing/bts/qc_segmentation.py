"""Stage 4 QC: random walker tumour segmentation overlaid on T1ce, with the
six biopsy markers drawn on top.

One panel per biopsy marker, each at that marker's own slice, so every
histologically confirmed point is visible against what the walker produced.

Orientation is the whole reason this module exists rather than a few lines of
matplotlib. The display transform is `rot90+fliplr` (see docs/PIPELINE.md
section 4.4): a naive `np.rot90` is a left-right mirror, and on a unilateral
tumour that silently swaps hemispheres without looking wrong. Two guards:

  * marker positions are never computed with index arithmetic -- each marker's
    own sphere mask is pushed through the *same* `forward()` as the image, and
    its centroid is read off the result, so image and overlay cannot disagree;
  * `--verify` round-trips every centroid back through `display_to_voxel` and
    compares against the recorded voxel index, which fails loudly on a mirror.

The L/R side labels are derived from the affine, not assumed.

Usage:
    python -m bts.qc_segmentation derivatives/preproc/sub-01 \
        derivatives/seg/sweep/beta-300 derivatives/qc/seg --subject sub-01 \
        --markers derivatives/markers/sub-01 --beta 300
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
from matplotlib.lines import Line2D

from bts.orient import display_to_voxel, forward

ORIENT = "rot90+fliplr"          # radiological, matches the biopsy film

# Warm palette for the markers; the segmentation overlay is cyan so the two
# never compete for the same hue.
MARKER_COLOUR = {
    "tumor_core":         "#ff3b30",
    "necrosis":           "#ff9f0a",
    "infiltrative_edema": "#ffd60a",
    "reactive_edema":     "#32d74b",
    "normal":             "#ffffff",
}
SEG_COLOUR = "#00d4ff"


def _win(a):
    v = a[np.isfinite(a) & (a != 0)]
    if v.size == 0:
        return 0.0, 1.0
    return tuple(np.percentile(v, [1, 99]))


def _disp(vol_slice):
    return forward(ORIENT)(vol_slice)


def _lr_labels(affine) -> tuple[str, str]:
    """(left edge of panel, right edge of panel) in patient anatomy.

    Display column X maps to voxel i = nx-1-X under rot90+fliplr, so increasing
    X walks the i axis backwards. Whether that is towards patient-Right or
    patient-Left depends on the sign of the affine's i->x column, which is read
    here rather than assumed.
    """
    x_per_i = float(affine[0, 0])            # RAS +x is patient Right
    # X increases -> i decreases -> x changes by -x_per_i
    return ("L", "R") if -x_per_i > 0 else ("R", "L")


def figure(preproc_dir, seg_dir, out_png, subject, markers_dir, mode="binary",
           beta=None, verify=True):
    ref = nib.load(os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz"))
    t1ce = ref.get_fdata()
    brain = nib.load(os.path.join(
        preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0

    seg_p = os.path.join(seg_dir, f"{subject}_rw-{mode}-tumour.nii.gz")
    tumour = nib.load(seg_p).get_fdata() > 0

    meta = json.load(open(os.path.join(
        markers_dir, f"{subject}_biopsy-labels.json")))
    markers = meta["markers"]

    # Each marker keeps its own sphere mask; the mask -- not a coordinate -- is
    # what gets transformed, so the overlay cannot drift from the image.
    spheres = {}
    for m in markers:
        p = os.path.join(markers_dir,
                         f"{subject}_biopsy-{m['id']}-{m['label']}.nii.gz")
        spheres[m["id"]] = nib.load(p).get_fdata() > 0

    nx, ny = t1ce.shape[0], t1ce.shape[1]
    lo, hi = _win(t1ce[brain])
    left_lab, right_lab = _lr_labels(ref.affine)

    # Common crop to the brain, computed in display space so every panel shares
    # a frame and the marker positions stay comparable between panels.
    bdisp = np.zeros(_disp(brain[:, :, 0]).shape, bool)
    for k in range(brain.shape[2]):
        if brain[:, :, k].any():
            bdisp |= _disp(brain[:, :, k])
    rr, cc = np.where(bdisp)
    r0, r1 = max(rr.min() - 4, 0), min(rr.max() + 5, bdisp.shape[0])
    c0, c1 = max(cc.min() - 4, 0), min(cc.max() + 5, bdisp.shape[1])

    checks, rows = [], []
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.5), facecolor="#0d0d0f")

    order = sorted(markers, key=lambda m: m["voxel"][2])
    for ax, m in zip(axes.ravel(), order):
        i, j, k = m["voxel"]
        img = _disp(t1ce[:, :, k])
        seg = _disp(tumour[:, :, k])

        ax.imshow(img[r0:r1, c0:c1], cmap="gray", vmin=lo, vmax=hi,
                  interpolation="nearest")

        # Translucent fill plus a hard contour: the fill shows extent, the
        # contour shows exactly where the boundary sits.
        if seg.any():
            rgba = np.zeros((*seg.shape, 4))
            rgba[seg] = matplotlib.colors.to_rgba(SEG_COLOUR, 0.28)
            ax.imshow(rgba[r0:r1, c0:c1], interpolation="nearest")
            ax.contour(seg[r0:r1, c0:c1].astype(float), levels=[0.5],
                       colors=[SEG_COLOUR], linewidths=1.6)

        # Every marker whose sphere reaches this slice, not just the panel's own.
        for mm in markers:
            sl = _disp(spheres[mm["id"]][:, :, k])
            if not sl.any():
                continue
            col = MARKER_COLOUR[mm["label"]]
            own = mm["id"] == m["id"]
            ax.contour(sl[r0:r1, c0:c1].astype(float), levels=[0.5],
                       colors=[col], linewidths=1.8 if own else 1.0)
            r_, c_ = np.where(sl)
            cy, cx = r_.mean() - r0, c_.mean() - c0
            ax.add_patch(plt.Circle((cx, cy), 11, fill=False, ec=col,
                                    lw=1.6 if own else 0.9,
                                    alpha=1.0 if own else 0.55))
            if own:
                ax.annotate(f"{mm['id']}  {mm['label']}",
                            xy=(cx, cy), xytext=(cx + 26, cy - 26),
                            color=col, fontsize=10, fontweight="bold",
                            arrowprops=dict(arrowstyle="-", color=col, lw=1.0))
                # Reported for orientation, not as a test: a seed marker is
                # inside its own class by construction (see segment_rw).
                frac = float(tumour[spheres[mm["id"]]].mean())
                rows.append((mm["id"], mm["label"], k, round(frac, 3)))

        if verify:
            sl = _disp(spheres[m["id"]][:, :, k])
            r_, c_ = np.where(sl)
            bi, bj = display_to_voxel(ORIENT, c_.mean(), r_.mean(), nx, ny)
            checks.append((m["id"], (bi, bj), (i, j),
                           abs(bi - i) <= 1 and abs(bj - j) <= 1))

        ax.set_title(f"{m['id']}: {m['label']}   k={k}",
                     fontsize=11, color="#e8e8ea", pad=7)
        ax.text(0.015, 0.5, left_lab, transform=ax.transAxes, color="#8a8a8f",
                fontsize=11, va="center", fontweight="bold")
        ax.text(0.985, 0.5, right_lab, transform=ax.transAxes, color="#8a8a8f",
                fontsize=11, va="center", ha="right", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#2a2a2e")

    vox_ml = float(np.prod(ref.header.get_zooms()[:3])) / 1000
    ml = tumour.sum() * vox_ml
    frac = tumour.sum() / max(brain.sum(), 1)

    handles = [Line2D([], [], color=SEG_COLOUR, lw=2.4,
                      label=f"random walker tumour  ({ml:.0f} mL)")]
    handles += [Line2D([], [], color=c, lw=2.4, label=n)
                for n, c in MARKER_COLOUR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               labelcolor="#e8e8ea", fontsize=10.5,
               bbox_to_anchor=(0.5, 0.012))

    bstr = f"beta={beta:g}" if beta is not None else "random walker"
    fig.suptitle(
        f"{subject} — random walker tumour segmentation on T1ce, {bstr}\n"
        f"{ml:.0f} mL = {frac*100:.1f}% of the {brain.sum()*vox_ml:.0f} mL brain   |   "
        f"display {ORIENT} (radiological)   |   markers are 3 mm biopsy spheres, "
        f"faint rings = markers from other slices",
        fontsize=13, color="#e8e8ea", y=0.975)
    fig.tight_layout(rect=[0, 0.045, 1, 0.945])
    fig.savefig(out_png, dpi=130, facecolor="#0d0d0f")
    plt.close(fig)
    print("wrote", out_png)

    if verify:
        print("\norientation round-trip (display centroid -> voxel index):")
        allok = True
        for mid, got, want, ok in checks:
            allok &= ok
            print(f"  {mid:<4} display->{got}  recorded {want}  "
                  f"{'ok' if ok else 'MISMATCH'}")
        if not allok:
            raise SystemExit(
                "orientation round-trip FAILED - the overlay and the image "
                "disagree; do not use this figure.")
        print("  all markers round-trip within 1 voxel")

    print("\nmarker-in-segmentation (CIRCULAR for seeded markers, not a test):")
    for mid, lab, k, f in rows:
        print(f"  {mid:<4}{lab:<20} k={k:<5} fraction inside tumour {f:.2f}")
    return out_png


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preproc_dir")
    ap.add_argument("seg_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--markers", required=True)
    ap.add_argument("--mode", choices=["binary", "multi"], default="binary")
    ap.add_argument("--beta", type=float, default=None,
                    help="Only for the title; the segmentation is read from disk.")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    figure(a.preproc_dir, a.seg_dir,
           os.path.join(a.out_dir, f"{a.subject}_qc-rw-{a.mode}.png"),
           a.subject, a.markers, a.mode, a.beta, not a.no_verify)


if __name__ == "__main__":
    main()

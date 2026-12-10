"""Stage 1 QC: brain mask and cross-modality registration.

Two things can silently ruin everything downstream and neither shows up as an
error:

  * A brain mask that clips the tumour. It would delete the thing being
    segmented, and the volume figure alone will not reveal it -- a mask can be
    the right size and still cut the lesion.
  * A registration that converged to a plausible-looking wrong answer. Metric
    values do not distinguish this; overlaid anatomy does.

Usage:
    python -m bts.qc_preproc derivatives/preproc/sub-01 derivatives/qc/preproc --subject sub-01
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

from bts.orient import forward

ORIENT = "rot90+fliplr"       # radiological, matches the biopsy film
MODS = ["t1", "t2", "flair", "adc", "dwi", "rcbv", "rcbf", "ttp", "mtt", "fa"]


def _win(a):
    v = a[np.isfinite(a)]
    v = v[v != 0]
    if v.size == 0:
        return 0.0, 1.0
    return tuple(np.percentile(v, [1, 99]))


def mask_figure(preproc_dir, subject, out_png, markers_json=None):
    ref = nib.load(os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz"))
    vol = ref.get_fdata()
    m = nib.load(os.path.join(preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0

    zs = np.where(m.any(axis=(0, 1)))[0]
    picks = np.linspace(zs.min() + 5, zs.max() - 5, 8).astype(int)

    marker_k = set()
    if markers_json and os.path.exists(markers_json):
        for r in json.load(open(markers_json))["markers"]:
            marker_k.add(int(r["voxel"][2]))

    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    lo, hi = _win(vol)
    for ax, k in zip(axes.ravel(), picks):
        d = forward(ORIENT)(vol[:, :, k])
        mm = forward(ORIENT)(m[:, :, k])
        ax.imshow(d, cmap="gray", vmin=lo, vmax=hi)
        ax.contour(mm.astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=1.3)
        tag = f"k={k}" + ("  (marker slice)" if k in marker_k else "")
        ax.set_title(tag, fontsize=10)
        ax.axis("off")
    ml = m.sum() * float(np.prod(ref.header.get_zooms()[:3])) / 1000
    fig.suptitle(f"{subject} — brain mask (red) on normalised T1ce   |   {ml:.0f} mL\n"
                 f"check: does the contour cut into the tumour anywhere?",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=95, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out_png)


def registration_figure(preproc_dir, subject, out_png, k=None):
    ref = nib.load(os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz"))
    rv = ref.get_fdata()
    m = nib.load(os.path.join(preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0
    if k is None:
        zs = np.where(m.any(axis=(0, 1)))[0]
        k = int(np.median(zs))

    avail = [x for x in MODS
             if os.path.exists(os.path.join(preproc_dir, f"{subject}_{x}.nii.gz"))]
    ncol = 5
    nrow = int(np.ceil(len(avail) / ncol))
    fig, axg = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.7 * nrow))
    axes = np.atleast_1d(axg).ravel()

    R = forward(ORIENT)(rv[:, :, k])
    rlo, rhi = _win(R)
    Rn = np.clip((R - rlo) / max(rhi - rlo, 1e-6), 0, 1)

    for ax, mod in zip(axes, avail):
        mv = nib.load(os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")).get_fdata()
        M = forward(ORIENT)(mv[:, :, k])
        mlo, mhi = _win(M)
        Mn = np.clip((M - mlo) / max(mhi - mlo, 1e-6), 0, 1)
        rgb = np.zeros((*Rn.shape, 3))
        rgb[..., 0] = Mn        # moving  -> red
        rgb[..., 1] = Rn        # T1ce    -> green
        ax.imshow(rgb)
        ax.set_title(f"{mod.upper()} (red) vs T1ce (green)", fontsize=10)
        ax.axis("off")
    for extra in axes[len(avail):]:
        extra.axis("off")
    fig.suptitle(f"{subject} — registration overlay, k={k}\n"
                 f"aligned structures appear yellow; red/green fringes mean misalignment",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=95, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out_png)


def marker_check(preproc_dir, subject, markers_json, brain_mask=None) -> list:
    """Re-sample every marker on the preprocessed (registered, normalised) data.

    Values are z-scores within the brain mask, so they are directly comparable
    across modalities -- unlike the raw intensities sampled before registration.
    """
    if not os.path.exists(markers_json):
        return []
    data = json.load(open(markers_json))
    ref = nib.load(os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz"))
    mask = nib.load(os.path.join(preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0

    vols = {}
    for mod in ["t1", "t1ce", "flair", "t2", "adc", "rcbv", "fa"]:
        p = os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")
        if os.path.exists(p):
            vols[mod] = nib.load(p).get_fdata()

    rows = []
    for r in data["markers"]:
        i, j, k = r["voxel"]
        sl = tuple(slice(max(v - 3, 0), v + 4) for v in (i, j, k))
        rec = {"id": r["id"], "label": r["label"], "voxel": [i, j, k],
               "in_brain_mask": bool(mask[i, j, k])}
        for mod, v in vols.items():
            rec[mod] = float(np.mean(v[sl]))
        rows.append(rec)

    hdr = [m for m in ["t1", "t1ce", "flair", "adc", "fa", "rcbv"] if m in vols]
    print(f"\nMarker values on preprocessed data (z-score within brain mask)")
    print(f"{'marker':<24}{'inMask':>7}" + "".join(f"{h:>8}" for h in hdr))
    print("-" * (31 + 8 * len(hdr)))
    for r in rows:
        name = f"{r['id']}:{r['label']}"
        flag = "yes" if r["in_brain_mask"] else "NO!"
        print(f"{name:<24}{flag:>7}" + "".join(f"{r[h]:8.2f}" for h in hdr))
    out = [r for r in rows if not r["in_brain_mask"]]
    if out:
        print(f"\n  !! {len(out)} marker(s) fall OUTSIDE the brain mask: "
              f"{[r['id'] for r in out]}")
        print("     The mask is clipping labelled tissue -- inspect before proceeding.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preproc_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--markers", default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    mj = a.markers or f"derivatives/markers/{a.subject}/{a.subject}_biopsy-labels.json"

    mask_figure(a.preproc_dir, a.subject,
                os.path.join(a.out_dir, f"{a.subject}_qc-brainmask.png"), mj)
    registration_figure(a.preproc_dir, a.subject,
                        os.path.join(a.out_dir, f"{a.subject}_qc-registration.png"))
    rows = marker_check(a.preproc_dir, a.subject, mj)
    if rows:
        with open(os.path.join(a.out_dir, f"{a.subject}_qc-markers.json"), "w") as fh:
            json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()

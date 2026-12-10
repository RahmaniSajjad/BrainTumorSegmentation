"""Registration QC for a clinical reviewer: whole-brain, not tumour-centred.

Reviewer request (2026-08-09, point 8): the existing biopsy-point crops show that
points sit in plausible locations, but they do not demonstrate registration.
Registration must be judged from whole-brain anatomy, including normal structures
well away from the lesion, because a transform can look convincing near a large
mass and be wrong at the periphery.

One figure per modality. Each shows several axial levels spanning the brain, in
two complementary representations:

  * **checkerboard** — alternating tiles of T1CE and the registered modality.
    Anatomy that continues smoothly across a tile edge is aligned; a step at the
    boundary is misalignment, and the tile grid makes it visible at a glance.
  * **edge overlay** — Sobel edges of the registered modality drawn over T1CE.
    Boundaries that trace the T1CE anatomy are aligned. This is the more
    sensitive of the two for small shifts.

**Read the checkerboard row with caution for parametric maps.** ADC, FA and the
perfusion maps have contrast that is close to orthogonal to T1CE — FA is near
zero in grey matter and high in tracts, T1CE is the reverse — so alternating
tiles show two dissimilar-looking images rather than one continuous anatomy, and
apparent "steps" at tile edges are contrast differences, not misalignment. For
those modalities the edge-overlay row is the informative one, and
`bts.epi_distortion` is what actually quantifies their residual mis-shape.

**These figures also cannot show EPI distortion directly**, because the
preprocessed volumes are z-scored inside the T1CE brain mask and zeroed outside —
each modality's own extent has already been clipped to the reference. Use
`bts.epi_distortion`, which re-resamples the raw volume unmasked and compares
brain boundaries.

Slice levels are chosen by brain coverage, not by lesion position, so at least
some panels show tissue remote from the tumour.

Usage:
    python -m bts.qc_registration derivatives/preproc/sub-01 \\
        derivatives/qc/registration --subject sub-01
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

from bts.orient import forward

ORIENT = "rot90+fliplr"
MODALITIES = ["t1", "t2", "flair", "adc", "dwi", "fa", "rcbv", "rcbf", "ttp", "mtt"]
# EPI-based; rigid registration cannot correct their geometric distortion.
EPI = {"adc", "dwi", "fa", "rcbv", "rcbf", "ttp", "mtt"}


def _norm(a, mask=None):
    v = a[mask] if mask is not None else a[np.isfinite(a)]
    v = v[v != 0]
    if v.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def _checker(fixed, moving, tiles=8):
    h, w = fixed.shape
    s = max(h // tiles, 4)
    Y, X = np.mgrid[0:h, 0:w]
    m = (((X // s) + (Y // s)) % 2) == 0
    return np.where(m, fixed, moving)


def _edges(a, mask):
    sm = ndimage.gaussian_filter(a, 1.0)
    g = np.hypot(ndimage.sobel(sm, 0), ndimage.sobel(sm, 1))
    g = g * mask
    if g.max() <= 0:
        return np.zeros_like(g, bool)
    return g > np.percentile(g[mask & (g > 0)], 88) if (mask & (g > 0)).any() else np.zeros_like(g, bool)


def figure_for(preproc_dir, subject, mod, out_png, n_levels=4):
    ref = nib.load(os.path.join(preproc_dir, f"{subject}_t1ce.nii.gz"))
    fixed = ref.get_fdata()
    brain = nib.load(os.path.join(preproc_dir, f"{subject}_brainmask.nii.gz")).get_fdata() > 0
    mv = nib.load(os.path.join(preproc_dir, f"{subject}_{mod}.nii.gz")).get_fdata()

    zs = np.where(brain.any(axis=(0, 1)))[0]
    # Spread across the brain by coverage, deliberately not centred on the lesion.
    levels = np.percentile(zs, np.linspace(20, 80, n_levels)).astype(int)

    fig, axes = plt.subplots(2, n_levels, figsize=(4.0 * n_levels, 8.4),
                             facecolor="#0d0d0f")
    for c, k in enumerate(levels):
        F = forward(ORIENT)(fixed[:, :, k])
        M = forward(ORIENT)(mv[:, :, k])
        B = forward(ORIENT)(brain[:, :, k])
        Fn, Mn = _norm(F, B), _norm(M, B)

        ax = axes[0][c]
        ax.imshow(_checker(Fn, Mn), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"k={k}", color="#e8e8ea", fontsize=10)
        if c == 0:
            ax.set_ylabel("checkerboard", color="#e8e8ea", fontsize=11)

        ax = axes[1][c]
        ax.imshow(Fn, cmap="gray", vmin=0, vmax=1)
        e = _edges(Mn, B)
        rgba = np.zeros((*e.shape, 4))
        rgba[e] = (1.0, 0.23, 0.19, 0.85)
        ax.imshow(rgba)
        if c == 0:
            ax.set_ylabel(f"{mod.upper()} edges on T1CE", color="#e8e8ea", fontsize=11)

        for a in (axes[0][c], axes[1][c]):
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_color("#2a2a2e")

    warn = ("   ⚠ EPI acquisition — residual geometric distortion is expected and "
            "is NOT correctable by rigid registration" if mod in EPI else "")
    fig.suptitle(f"{subject} — {mod.upper()} registered to T1CE   |   "
                 f"rigid, Mattes MI, linear interpolation{warn}\n"
                 f"levels chosen by brain coverage, not lesion position",
                 color="#e8e8ea", fontsize=12.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=110, facecolor="#0d0d0f")
    plt.close(fig)
    print("wrote", out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preproc_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--modalities", nargs="*", default=None)
    ap.add_argument("--levels", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    mods = a.modalities or [m for m in MODALITIES
                            if os.path.exists(os.path.join(a.preproc_dir,
                                                           f"{a.subject}_{m}.nii.gz"))]
    for m in mods:
        figure_for(a.preproc_dir, a.subject, m,
                   os.path.join(a.out_dir, f"{a.subject}_reg-{m}.png"), a.levels)


if __name__ == "__main__":
    main()

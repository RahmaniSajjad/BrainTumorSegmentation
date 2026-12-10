"""Stage 3 QC figure: the A/B contrast, and what it looks like on one case.

Top row is the actual experiment -- paired WT Dice under sub-01's sparse
supervision (A) against the dense-oracle upper bound (B) on the same cases and
the same solver. Bottom row is a representative case chosen at the *median* of
condition A, not the best one.

Orientation is derived from the affine rather than assumed: BraTS is stored
L-first, sub-01 R-first, so the same display transform puts them in opposite
conventions and the side labels must follow the header.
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

from bts.orient import forward
from bts.qc_segmentation import _lr_labels

ORIENT = "rot90+fliplr"
C_A, C_B, C_GT = "#ff453a", "#00d4ff", "#32d74b"


def _win(a):
    v = a[np.isfinite(a) & (a != 0)]
    return (0.0, 1.0) if v.size == 0 else tuple(np.percentile(v, [1, 99]))


def figure(pilotA, pilotB, case_root, pred_a_dir, pred_b_dir, out_png,
           regions=(1, 2, 3)):
    A = {r["case"]: r for r in json.load(open(pilotA))
         if r.get("status") == "ok" and r.get("probabilities_valid")}
    B = {r["case"]: r for r in json.load(open(pilotB))
         if r.get("status") == "ok" and r.get("probabilities_valid")}
    common = sorted(set(A) & set(B))
    da = np.array([A[c]["WT_dice"] for c in common])
    db = np.array([B[c]["WT_dice"] for c in common])

    fig = plt.figure(figsize=(16.5, 11.2), facecolor="#0d0d0f")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.22,
                          wspace=0.12)

    # ---- top-left: paired slopes ----------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    for x, y in zip(da, db):
        ax.plot([0, 1], [x, y], color="#8a8a8f", lw=1.0, alpha=0.7, zorder=1)
    ax.scatter(np.zeros_like(da), da, s=42, color=C_A, zorder=3, label="A sparse")
    ax.scatter(np.ones_like(db), db, s=42, color=C_B, zorder=3, label="B dense")
    ax.set_xlim(-0.35, 1.35); ax.set_xticks([0, 1])
    ax.set_xticklabels(["A\nsub-01 regime", "B\ndense oracle"], color="#e8e8ea")
    ax.set_ylabel("whole-tumour Dice", color="#e8e8ea")
    ax.set_title(f"paired, same {len(common)} cases\nB > A in "
                 f"{int((db>da).sum())}/{len(common)}",
                 color="#e8e8ea", fontsize=11)
    ax.set_ylim(0, 1)

    # ---- top-middle: distributions --------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    bp = ax2.boxplot([da, db], patch_artist=True, widths=0.55,
                     medianprops=dict(color="#0d0d0f", lw=2))
    for patch, col in zip(bp["boxes"], (C_A, C_B)):
        patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor(col)
    for el in ("whiskers", "caps"):
        for ln in bp[el]:
            ln.set_color("#8a8a8f")
    ax2.set_xticklabels(["A sparse", "B dense"], color="#e8e8ea")
    ax2.set_ylabel("whole-tumour Dice", color="#e8e8ea")
    ax2.set_ylim(0, 1)
    ax2.set_title(f"median  A {np.median(da):.3f}   B {np.median(db):.3f}\n"
                  f"median paired gap {np.median(db-da):.3f}",
                  color="#e8e8ea", fontsize=11)

    # ---- top-right: the volume story ------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    fa = np.array([A[c]["pred_frac_of_brain"] for c in common]) * 100
    fb = np.array([B[c]["pred_frac_of_brain"] for c in common]) * 100
    ax3.scatter(fa, da, s=42, color=C_A, label="A sparse")
    ax3.scatter(fb, db, s=42, color=C_B, label="B dense")
    ax3.set_xlabel("prediction as % of brain", color="#e8e8ea")
    ax3.set_ylabel("whole-tumour Dice", color="#e8e8ea")
    ax3.set_title("Dice against how much brain was claimed",
                  color="#e8e8ea", fontsize=11)
    ax3.legend(frameon=False, labelcolor="#e8e8ea", fontsize=9)
    ax3.set_ylim(0, 1)

    for a in (ax, ax2, ax3):
        a.set_facecolor("#141416")
        a.tick_params(colors="#8a8a8f")
        for s in a.spines.values():
            s.set_color("#2a2a2e")

    # ---- bottom: representative case at A's median ----------------------
    med = float(np.median(da))
    case = common[int(np.argmin(np.abs(da - med)))]
    cdir = os.path.join(case_root, case)
    t1c = nib.load(os.path.join(cdir, f"{case}-t1c.nii.gz"))
    vol = t1c.get_fdata()
    seg = nib.load(os.path.join(cdir, f"{case}-seg.nii.gz")).get_fdata().astype(int)
    pa = nib.load(os.path.join(pred_a_dir, f"{case}_pred-sparse.nii.gz")).get_fdata() > 0
    pb = nib.load(os.path.join(pred_b_dir, f"{case}_pred-dense.nii.gz")).get_fdata() > 0
    gt = np.isin(seg, regions)

    zs = np.where(gt.any(axis=(0, 1)))[0]
    ks = np.linspace(zs.min(), zs.max(), 5).astype(int)[1:4]
    lo, hi = _win(vol)
    left_lab, right_lab = _lr_labels(t1c.affine)

    for col, k in enumerate(ks):
        axx = fig.add_subplot(gs[1, col])
        axx.imshow(forward(ORIENT)(vol[:, :, k]), cmap="gray", vmin=lo, vmax=hi)
        for m, c, lw in ((pa, C_A, 1.4), (pb, C_B, 1.4), (gt, C_GT, 1.8)):
            s = forward(ORIENT)(m[:, :, k]).astype(float)
            if s.any():
                axx.contour(s, levels=[0.5], colors=[c], linewidths=lw)
        axx.set_title(f"k={k}", color="#e8e8ea", fontsize=10)
        axx.text(0.015, 0.5, left_lab, transform=axx.transAxes, color="#8a8a8f",
                 fontsize=10, va="center", fontweight="bold")
        axx.text(0.985, 0.5, right_lab, transform=axx.transAxes, color="#8a8a8f",
                 fontsize=10, va="center", ha="right", fontweight="bold")
        axx.set_xticks([]); axx.set_yticks([])
        for s in axx.spines.values():
            s.set_color("#2a2a2e")

    handles = [Line2D([], [], color=C_GT, lw=2.4, label="reference (whole tumour)"),
               Line2D([], [], color=C_A, lw=2.4,
                      label=f"A sparse — Dice {A[case]['WT_dice']:.2f}, "
                            f"{A[case]['pred_mL']:.0f} mL"),
               Line2D([], [], color=C_B, lw=2.4,
                      label=f"B dense — Dice {B[case]['WT_dice']:.2f}, "
                            f"{B[case]['pred_mL']:.0f} mL")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               labelcolor="#e8e8ea", fontsize=10.5, bbox_to_anchor=(0.5, 0.008))

    fig.suptitle(
        "BraTS-GLI 2024 pilot — sub-01's sparse biopsy regime (A) vs a dense "
        "ground-truth oracle (B), random walker beta=90, FLAIR/T1ce/T2\n"
        f"representative case {case} chosen at the median of A, not the best",
        color="#e8e8ea", fontsize=12.5, y=0.975)
    fig.savefig(out_png, dpi=125, facecolor="#0d0d0f", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_png)
    print(f"representative case: {case}  A={A[case]['WT_dice']:.3f} "
          f"B={B[case]['WT_dice']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pilotA"); ap.add_argument("pilotB")
    ap.add_argument("case_root"); ap.add_argument("pred_a"); ap.add_argument("pred_b")
    ap.add_argument("out_png")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out_png), exist_ok=True)
    figure(a.pilotA, a.pilotB, a.case_root, a.pred_a, a.pred_b, a.out_png)


if __name__ == "__main__":
    main()

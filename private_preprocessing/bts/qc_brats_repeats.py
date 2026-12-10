"""Stage 3b figure: the A/B contrast with condition A's seed-draw spread shown.

Same structure as `qc_brats.py` but every condition-A point becomes a
distribution over independent RNG draws, because the sparse regime is *defined*
by where the seeds land. A single-draw figure would hide exactly the uncertainty
this stage was run to measure.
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
from matplotlib.lines import Line2D

from bts.orient import forward
from bts.qc_segmentation import _lr_labels
from bts.run_brats import detect_layout

ORIENT = "rot90+fliplr"
C_A, C_B, C_GT = "#ff453a", "#00d4ff", "#32d74b"


def _win(a):
    v = a[np.isfinite(a) & (a != 0)]
    return (0.0, 1.0) if v.size == 0 else tuple(np.percentile(v, [1, 99]))


def load(a_glob, b_json):
    A = []
    for f in sorted(glob.glob(a_glob)):
        A.extend(json.load(open(f)))
    A = [r for r in A if r.get("status") == "ok" and r.get("probabilities_valid")]
    B = {r["case"]: r for r in json.load(open(b_json))
         if r.get("status") == "ok" and r.get("probabilities_valid")}
    by = {}
    for r in A:
        by.setdefault(r["case"], []).append(r)
    return by, B


def figure(a_glob, b_json, case_root, pred_a, pred_b, out_png, regions=(1, 2, 4)):
    by, B = load(a_glob, b_json)
    cases = sorted(c for c in by if c in B)
    draws = [np.array([r["WT_dice"] for r in by[c]]) for c in cases]
    bvals = np.array([B[c]["WT_dice"] for c in cases])
    order = np.argsort([d.mean() for d in draws])
    cases = [cases[i] for i in order]
    draws = [draws[i] for i in order]
    bvals = bvals[order]
    alld = np.concatenate(draws)

    fig = plt.figure(figsize=(17.5, 11.6), facecolor="#0d0d0f")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.12], hspace=0.26, wspace=0.16)

    # ---- per-case draw spread -------------------------------------------
    ax = fig.add_subplot(gs[0, :2])
    x = np.arange(len(cases))
    bp = ax.boxplot(draws, positions=x, widths=0.6, patch_artist=True,
                    medianprops=dict(color="#0d0d0f", lw=1.6), showfliers=False)
    for p in bp["boxes"]:
        p.set_facecolor(C_A); p.set_alpha(0.65); p.set_edgecolor(C_A)
    for el in ("whiskers", "caps"):
        for ln in bp[el]:
            ln.set_color("#8a8a8f")
    for xi, d in zip(x, draws):
        ax.scatter(np.full_like(d, xi) + np.linspace(-0.16, 0.16, len(d)), d,
                   s=11, color="#ffd60a", zorder=4, alpha=0.9)
    ax.scatter(x, bvals, s=60, marker="D", color=C_B, zorder=5,
               edgecolor="#0d0d0f", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("BraTS2021_", "") for c in cases],
                       rotation=60, ha="right", fontsize=8, color="#8a8a8f")
    ax.set_ylabel("whole-tumour Dice", color="#e8e8ea")
    ax.set_ylim(0, 1)
    ax.set_title("condition A: 10 independent seed draws per case (yellow points, "
                 "red box)   vs   condition B: dense oracle (blue diamond)",
                 color="#e8e8ea", fontsize=11)

    # ---- pooled distributions -------------------------------------------
    ax2 = fig.add_subplot(gs[0, 2])
    bp2 = ax2.boxplot([alld, bvals], patch_artist=True, widths=0.55,
                      medianprops=dict(color="#0d0d0f", lw=2))
    for p, col in zip(bp2["boxes"], (C_A, C_B)):
        p.set_facecolor(col); p.set_alpha(0.75); p.set_edgecolor(col)
    for el in ("whiskers", "caps"):
        for ln in bp2[el]:
            ln.set_color("#8a8a8f")
    ax2.set_xticklabels([f"A\nall {len(alld)} draws", f"B\n{len(bvals)} cases"],
                        color="#e8e8ea")
    ax2.set_ylabel("whole-tumour Dice", color="#e8e8ea")
    ax2.set_ylim(0, 1)
    beats = int(sum(b > d.max() for b, d in zip(bvals, draws)))
    ax2.set_title(f"median A {np.median(alld):.3f}   B {np.median(bvals):.3f}\n"
                  f"B beats A's *best* draw in {beats}/{len(cases)} cases",
                  color="#e8e8ea", fontsize=11)

    for a in (ax, ax2):
        a.set_facecolor("#141416")
        a.tick_params(colors="#8a8a8f")
        for s in a.spines.values():
            s.set_color("#2a2a2e")

    # ---- representative case at A's median ------------------------------
    med = float(np.median([d.mean() for d in draws]))
    ci = int(np.argmin(np.abs(np.array([d.mean() for d in draws]) - med)))
    case = cases[ci]
    cdir = os.path.join(case_root, case)
    sep = detect_layout(cdir)["sep"]
    t1c = nib.load(os.path.join(cdir, f"{case}{sep}t1ce.nii.gz"))
    vol = t1c.get_fdata()
    seg = nib.load(os.path.join(cdir, f"{case}{sep}seg.nii.gz")).get_fdata().astype(int)
    pa = nib.load(os.path.join(pred_a, f"{case}_pred-sparse.nii.gz")).get_fdata() > 0
    pb = nib.load(os.path.join(pred_b, f"{case}_pred-dense.nii.gz")).get_fdata() > 0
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

    dsel = draws[ci]
    handles = [
        Line2D([], [], color=C_GT, lw=2.4, label="reference (whole tumour)"),
        Line2D([], [], color=C_A, lw=2.4,
               label=f"A sparse, draw 0 — Dice {by[case][0]['WT_dice']:.2f} "
                     f"(10 draws: {dsel.min():.2f}–{dsel.max():.2f})"),
        Line2D([], [], color=C_B, lw=2.4, label=f"B dense — Dice {B[case]['WT_dice']:.2f}")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               labelcolor="#e8e8ea", fontsize=10.5, bbox_to_anchor=(0.5, 0.008))
    fig.suptitle(
        "BraTS 2021 (pre-operative, matched to sub-01) — sub-01's sparse biopsy "
        "regime vs dense oracle, random walker beta=90, FLAIR/T1ce/T2\n"
        f"representative case {case}, chosen at the median of A across draws",
        color="#e8e8ea", fontsize=12.5, y=0.975)
    fig.savefig(out_png, dpi=125, facecolor="#0d0d0f", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_png)
    print(f"representative {case}: A draws {dsel.min():.3f}-{dsel.max():.3f}, "
          f"B {B[case]['WT_dice']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a_glob"); ap.add_argument("b_json"); ap.add_argument("case_root")
    ap.add_argument("pred_a"); ap.add_argument("pred_b"); ap.add_argument("out_png")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out_png), exist_ok=True)
    figure(a.a_glob, a.b_json, a.case_root, a.pred_a, a.pred_b, a.out_png)


if __name__ == "__main__":
    main()

"""Stage 4b figure: does abstention fix the leak?

Three panels, because the answer is not one number:

  1. fraction of brain claimed -- the mechanism test. If RF sat at ~38% like the
     walker, the abstention explanation in sections 6c.6 / 12.8 would be wrong.
  2. threshold sweep -- Dice and brain-fraction together, because a threshold
     that improves Dice by shrinking the prediction has to be read on both axes.
  3. per-case seed-draw spread, walker vs forest -- section 12.6's lottery,
     re-measured for a method that can abstain.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_RW, C_RF, C_B = "#ff453a", "#ffd60a", "#00d4ff"


def _load(pat):
    rows = []
    for f in sorted(glob.glob(pat)):
        rows.extend(json.load(open(f)))
    return [r for r in rows if r.get("status") == "ok" and r.get("probabilities_valid")]


def figure(rfa, rfb, rwa, rwb, out_png):
    RFA, RFB = _load(rfa), {r["case"]: r for r in _load(rfb)}
    RWA, RWB = _load(rwa), {r["case"]: r for r in _load(rwb)}
    rf_by, rw_by = {}, {}
    for r in RFA:
        rf_by.setdefault(r["case"], []).append(r)
    for r in RWA:
        rw_by.setdefault(r["case"], []).append(r)
    cases = sorted(set(rf_by) & set(rw_by))

    fig = plt.figure(figsize=(17.5, 10.6), facecolor="#0d0d0f")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.32, wspace=0.24)

    # ---- 1. fraction of brain claimed -----------------------------------
    ax = fig.add_subplot(gs[0, 0])
    rwf = np.array([r["pred_frac_of_brain"] for c in cases for r in rw_by[c]]) * 100
    rff = np.array([r["pred_frac_of_brain"] for c in cases for r in rf_by[c]]) * 100
    bf = np.array([RFB[c]["pred_frac_of_brain"] for c in cases if c in RFB]) * 100
    bp = ax.boxplot([rwf, rff, bf], patch_artist=True, widths=0.6,
                    medianprops=dict(color="#0d0d0f", lw=2))
    for p, col in zip(bp["boxes"], (C_RW, C_RF, C_B)):
        p.set_facecolor(col); p.set_alpha(0.75); p.set_edgecolor(col)
    for el in ("whiskers", "caps"):
        for ln in bp[el]:
            ln.set_color("#8a8a8f")
    ax.axhline(38.1, color=C_RW, ls="--", lw=1.2, alpha=0.8)
    ax.text(3.35, 38.1, " walker\n median", color=C_RW, fontsize=8, va="center")
    ax.set_xticklabels(["walker\nsparse", "forest\nsparse", "forest\ndense"],
                       color="#e8e8ea")
    ax.set_ylabel("% of brain claimed", color="#e8e8ea")
    ax.set_title(f"THE MECHANISM TEST\nwalker {np.median(rwf):.1f}%  →  "
                 f"forest {np.median(rff):.1f}%", color="#e8e8ea", fontsize=11)

    # ---- 2. threshold sweep ---------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ths = sorted(RFA[0]["sweep"].keys(), key=float)
    dm = [np.median([r["sweep"][t]["WT_dice"] for c in cases for r in rf_by[c]]) for t in ths]
    fm = [np.median([r["sweep"][t]["pred_frac_of_brain"] * 100
                     for c in cases for r in rf_by[c]]) for t in ths]
    x = [float(t) for t in ths]
    ax2.plot(x, dm, "-o", color=C_RF, lw=2, label="WT Dice")
    ax2.set_xlabel("probability threshold", color="#e8e8ea")
    ax2.set_ylabel("WT Dice", color=C_RF)
    ax2.set_ylim(0, 1)
    a2 = ax2.twinx()
    a2.plot(x, fm, "-s", color=C_B, lw=2, label="% of brain")
    a2.axhline(38.1, color=C_RW, ls="--", lw=1.2, alpha=0.8)
    a2.set_ylabel("% of brain claimed", color=C_B)
    a2.set_ylim(0, 45)
    a2.tick_params(colors="#8a8a8f")
    for s in a2.spines.values():
        s.set_color("#2a2a2e")
    ax2.set_title("threshold sweep — Dice rises as the\nprediction shrinks; never "
                  "reaches walker's 38%", color="#e8e8ea", fontsize=11)

    # ---- 3. lottery span -------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    rw_rng = [np.ptp([r["WT_dice"] for r in rw_by[c]]) for c in cases]
    rf_rng = [np.ptp([r["WT_dice"] for r in rf_by[c]]) for c in cases]
    bp3 = ax3.boxplot([rw_rng, rf_rng], patch_artist=True, widths=0.55,
                      medianprops=dict(color="#0d0d0f", lw=2))
    for p, col in zip(bp3["boxes"], (C_RW, C_RF)):
        p.set_facecolor(col); p.set_alpha(0.75); p.set_edgecolor(col)
    for el in ("whiskers", "caps"):
        for ln in bp3[el]:
            ln.set_color("#8a8a8f")
    ax3.set_xticklabels(["walker", "forest"], color="#e8e8ea")
    ax3.set_ylabel("per-case Dice range over 10 seed draws", color="#e8e8ea")
    ax3.set_title(f"THE LOTTERY GETS WORSE\nmedian range {np.median(rw_rng):.3f} "
                  f"→ {np.median(rf_rng):.3f}", color="#e8e8ea", fontsize=11)

    # ---- 4. per-case spread, both methods --------------------------------
    ax4 = fig.add_subplot(gs[1, :])
    order = np.argsort([np.mean([r["WT_dice"] for r in rf_by[c]]) for c in cases])
    cs = [cases[i] for i in order]
    xs = np.arange(len(cs))
    for xi, c in zip(xs, cs):
        dw = [r["WT_dice"] for r in rw_by[c]]
        df = [r["WT_dice"] for r in rf_by[c]]
        ax4.scatter([xi - 0.16] * len(dw), dw, s=15, color=C_RW, alpha=0.85)
        ax4.scatter([xi + 0.16] * len(df), df, s=15, color=C_RF, alpha=0.85)
        ax4.plot([xi - 0.16, xi - 0.16], [min(dw), max(dw)], color=C_RW, lw=1.2, alpha=0.6)
        ax4.plot([xi + 0.16, xi + 0.16], [min(df), max(df)], color=C_RF, lw=1.2, alpha=0.6)
        if c in RFB:
            ax4.scatter([xi], [RFB[c]["WT_dice"]], s=48, marker="D", color=C_B,
                        zorder=5, edgecolor="#0d0d0f", linewidth=0.5)
    ax4.set_xticks(xs)
    ax4.set_xticklabels([c.replace("BraTS2021_", "") for c in cs], rotation=60,
                        ha="right", fontsize=8, color="#8a8a8f")
    ax4.set_ylabel("whole-tumour Dice", color="#e8e8ea")
    ax4.set_ylim(0, 1)
    ax4.set_title("per case: 10 seed draws — walker (red) vs forest (yellow), "
                  "forest dense oracle (blue diamond)", color="#e8e8ea", fontsize=11)

    for a in (ax, ax2, ax3, ax4):
        a.set_facecolor("#141416")
        a.tick_params(colors="#8a8a8f")
        for s in a.spines.values():
            s.set_color("#2a2a2e")

    fig.suptitle(
        "Stage 4b — Random Forest as a test of the abstention explanation "
        "(BraTS 2021, 20 cases × 10 seed draws, sparse regime)\n"
        "abstention bounds the volume (38% → 16%) but makes the seed lottery wider",
        color="#e8e8ea", fontsize=12.5, y=0.975)
    fig.savefig(out_png, dpi=125, facecolor="#0d0d0f", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rfa"); ap.add_argument("rfb")
    ap.add_argument("rwa"); ap.add_argument("rwb"); ap.add_argument("out_png")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out_png), exist_ok=True)
    figure(a.rfa, a.rfb, a.rwa, a.rwb, a.out_png)


if __name__ == "__main__":
    main()

"""Stage 4c figure: what spatial regularisation fixes, and what it does not.

Left three panels track the metrics the section 13.3 regressions showed up on.
The right panel is the one that matters: the seed lottery, which regularisation
leaves untouched.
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

STEPS = ["raw", "cc", "crf"]
LABEL = {"raw": "RF raw", "cc": "+largest-CC", "crf": "+CRF"}
COL = {"raw": "#ffd60a", "cc": "#ff9f0a", "crf": "#32d74b"}
C_RW = "#ff453a"

# Random walker reference values, from sections 12.5 and 12.6.
RW = {"WT_dice": 0.355, "WT_hd95_mm": 44.7, "pred_frac_of_brain": 38.1,
      "contralateral_false_mL": 22.3, "within_share": 52.3}


def load(pat):
    rows = []
    for f in sorted(glob.glob(pat)):
        rows.extend(json.load(open(f)))
    return [r for r in rows if r.get("status") == "ok" and "ablation" in r]


def figure(a_glob, out_png):
    A = load(a_glob)
    by = {}
    for r in A:
        by.setdefault(r["case"], []).append(r)
    cases = sorted(by)

    fig, axes = plt.subplots(1, 4, figsize=(19, 5.4), facecolor="#0d0d0f")

    panels = [("WT_dice", "WT Dice", 1.0, False),
              ("WT_hd95_mm", "HD95 (mm)", None, True),
              ("contralateral_false_mL", "contralateral false (mL)", None, True),
              ("pred_frac_of_brain", "% of brain claimed", None, True)]

    for ax, (key, title, ymax, show_rw) in zip(axes, panels):
        data = []
        for s in STEPS:
            v = [r["ablation"][s][key] for c in cases for r in by[c]]
            if key == "pred_frac_of_brain":
                v = [x * 100 for x in v]
            data.append(np.array(v, float))
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color="#0d0d0f", lw=2))
        for p, s in zip(bp["boxes"], STEPS):
            p.set_facecolor(COL[s]); p.set_alpha(0.8); p.set_edgecolor(COL[s])
        for el in ("whiskers", "caps"):
            for ln in bp[el]:
                ln.set_color("#8a8a8f")
        if show_rw and key in RW:
            ax.axhline(RW[key], color=C_RW, ls="--", lw=1.4)
            ax.text(0.55, RW[key], " walker", color=C_RW, fontsize=8.5,
                    va="bottom")
        ax.set_xticklabels([LABEL[s] for s in STEPS], color="#e8e8ea", fontsize=9)
        ax.set_title(title, color="#e8e8ea", fontsize=11)
        if ymax:
            ax.set_ylim(0, ymax)
        ax.set_facecolor("#141416")
        ax.tick_params(colors="#8a8a8f")
        for sp in ax.spines.values():
            sp.set_color("#2a2a2e")

    # annotate the two verdicts
    axes[1].text(0.5, 0.03,
                 "HD95 improves but never\nreaches the walker",
                 transform=axes[1].transAxes, color="#e8e8ea", fontsize=9,
                 ha="center", va="bottom")

    fig.suptitle(
        "Stage 4c — spatial regularisation of the Random Forest "
        "(BraTS 2021, 20 cases × 10 seed draws, sparse regime).  "
        "Dashed red = random walker reference.\n"
        "Dice and contralateral leak improve; HD95 improves but stays worse than "
        "the walker; see the write-up for the seed lottery, which does not move.",
        color="#e8e8ea", fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=125, facecolor="#0d0d0f", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_png)

    # the finding that does not fit in a boxplot
    print("\nseed lottery (within-case share of variance):")
    for s in STEPS:
        vbc = [[r["ablation"][s]["WT_dice"] for r in by[c]] for c in cases]
        means = np.array([np.mean(v) for v in vbc])
        within = np.array([np.var(v, ddof=1) for v in vbc if len(v) > 1])
        vb, vw = means.var(ddof=1), within.mean()
        print(f"  {LABEL[s]:>12}: {vw/(vb+vw)*100:.1f}%   "
              f"median per-case range {np.median([np.ptp(v) for v in vbc]):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a_glob"); ap.add_argument("out_png")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out_png), exist_ok=True)
    figure(a.a_glob, a.out_png)


if __name__ == "__main__":
    main()

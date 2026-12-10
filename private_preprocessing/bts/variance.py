"""Between-case vs within-case (seed-placement) variance decomposition.

Promoted from the scratchpad because it produces §12.6 and §14.4 — the
load-bearing result of two sections and the basis of pre-registered bar 3
(§14.5). It is also the metric every subsequent stage is expected to report, so
it must be re-runnable rather than living in a temporary file.

The decomposition is the law of total variance over per-case draw sets:

    Var_total = Var_between(case means) + E[Var_within(case)]

The within-case share is the number that matters. §12.6 found 52.3% for the
random walker and §13.4 found 60.1% for the Random Forest — i.e. where the
biopsy needle landed accounts for more of the outcome than which patient was
being segmented. §14.4 then found spatial regularisation does not move it, which
is what isolates it as a property of the supervision rather than the model.

Interpretation depends on the model being deterministic given its seeds. Both
classical methods here are (`random_state=0` for the RF), so the within-case
variance is purely seed placement and not model stochasticity.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

from bts.evaluate import load_runs


def collect(pattern, metric="WT_dice", allow_legacy=False, require_valid=True):
    """case -> list of metric values, one per draw."""
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows.extend(load_runs(f, allow_legacy=allow_legacy))
    rows = [r for r in rows if r.get("status") == "ok"]
    if require_valid:
        rows = [r for r in rows if r.get("probabilities_valid", True)]
    by = {}
    for r in rows:
        if metric in r:
            by.setdefault(r["case"], []).append(float(r[metric]))
    return by


def decompose(by):
    """Returns between, within, within-share (%), and descriptive spread."""
    cases = sorted(by)
    means = np.array([np.mean(by[c]) for c in cases])
    within = np.array([np.var(by[c], ddof=1) for c in cases if len(by[c]) > 1])
    vb = float(means.var(ddof=1))
    vw = float(within.mean()) if within.size else float("nan")
    tot = vb + vw
    alld = np.concatenate([np.asarray(by[c]) for c in cases])
    rng = [float(np.ptp(by[c])) for c in cases]
    return {"n_cases": len(cases), "n_runs": int(alld.size),
            "between": vb, "within": vw, "total": tot,
            "within_share_pct": vw / tot * 100 if tot else float("nan"),
            "sd_ratio_within_over_between": float(np.sqrt(vw / vb)) if vb else float("nan"),
            "per_case_range_median": float(np.median(rng)),
            "per_case_range_max": float(np.max(rng)),
            "worst_draw": float(alld.min()), "best_draw": float(alld.max()),
            "lottery_span": float(alld.max() - alld.min())}


def report(pattern, metric="WT_dice", allow_legacy=False, per_case=True):
    by = collect(pattern, metric, allow_legacy)
    d = decompose(by)
    if per_case:
        print(f"{'case':>20} {'n':>3} {'median':>8} {'min':>8} {'max':>8} {'range':>8}")
        print("-" * 60)
        for c in sorted(by):
            v = np.array(by[c])
            print(f"{c:>20} {len(v):>3} {np.median(v):>8.3f} {v.min():>8.3f} "
                  f"{v.max():>8.3f} {np.ptp(v):>8.3f}")
    print(f"\nVARIANCE DECOMPOSITION ({metric}, {d['n_cases']} cases, "
          f"{d['n_runs']} runs)")
    print(f"  between-case {d['between']:.5f}   "
          f"({100 - d['within_share_pct']:.1f}% of total)")
    print(f"  within-case  {d['within']:.5f}   "
          f"({d['within_share_pct']:.1f}% of total)   <- seed placement")
    print(f"  total        {d['total']:.5f}")
    print(f"  within/between SD ratio {d['sd_ratio_within_over_between']:.3f}")
    print(f"  per-case range: median {d['per_case_range_median']:.3f}  "
          f"max {d['per_case_range_max']:.3f}")
    print(f"  lottery span: {d['worst_draw']:.3f}-{d['best_draw']:.3f} "
          f"({d['lottery_span']:.3f})")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pattern", help="glob over run files, e.g. 'A2021_s*.json'")
    ap.add_argument("--metric", default="WT_dice")
    ap.add_argument("--allow-legacy", action="store_true",
                    help="accept pre-sentinel bare-list run files")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    d = report(a.pattern, a.metric, a.allow_legacy)
    if a.json_out:
        json.dump(d, open(a.json_out, "w"), indent=2, default=float)


if __name__ == "__main__":
    main()

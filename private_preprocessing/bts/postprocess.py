"""Stage 4c: spatial regularisation for the Random Forest probability map.

§13 deliberately ran raw per-voxel RF to isolate abstention from spatial extent,
and found that abstention bounds the volume (38% -> 16% of brain) but leaves the
boundary wrong (HD95 44.7 -> 64.5 mm, contralateral false volume 22.3 -> 36.1
mL). Nobody would deploy that. This module adds the two things anyone actually
would, as **separate steps so each contribution is visible**:

  1. `largest_components` -- keep the connected components covering 95% of the
     predicted volume. Added on the hypothesis that §13.3's regressions were
     isolated speckle. **They are not**: §14.2 found this collapses a median of
     156 components to 1 while moving HD95 by only 2.2 mm, so RF's false
     positives are contiguous with the main mass. The step is retained because
     it is the cheapest possible fix and because measuring that it does *not*
     help is what identified the real failure mode.

  2. `crf_refine` -- edge-aware mean-field refinement of the probability map.

ON THE CRF, STATED PLAINLY: this is **not** Krahenbuhl-Koltun dense CRF.
`pydensecrf` and `SimpleCRF` both fail to build in this environment (Cython
metadata / wheel-build errors on both), so the fallback the Stage 4c brief
permits is used instead: a mean-field pass with a **Gaussian-edge** pairwise
term. The difference matters and should not be papered over -- a true dense CRF
uses a permutohedral lattice to apply a bilateral kernel over the full
(position, intensity) space, whereas this applies a spatial Gaussian whose
message passing is *attenuated across intensity edges*. It captures the same
intuition (labels should agree within a region and may disagree across a
boundary) with less expressive power. Any result here is therefore a *lower*
bound on what a real dense CRF would achieve.

The mean-field update, per iteration, with Q the tumour posterior:

    g       = exp(-|grad I|^2 / (2 sigma_g^2))       edge indicator, 1 inside a
                                                     region and ~0 on a boundary
    msg(x)  = [G_sigma * (Q g)](x) / [G_sigma * g](x)   normalised convolution,
                                                     so message passing does not
                                                     bleed across edges
    Q       <- sigmoid( logit_unary + w * (2 msg - 1) )

`msg` is the edge-aware local mean of Q, so `2 msg - 1` is positive where the
neighbourhood agrees on tumour and negative where it agrees on background. The
normalised convolution is what makes it edge-aware rather than plain smoothing:
voxels across a boundary carry weight ~0 in both numerator and denominator.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def largest_components(mask, coverage=0.95):
    """Keep the largest components that together cover `coverage` of the volume.

    Not strictly "the largest component": a genuinely multifocal tumour, or one
    split by a vessel in the mask, would be truncated by taking exactly one. The
    95% rule keeps real structure and drops the small-component tail, and
    degenerates to the single largest component when the prediction is already
    one blob -- which, per §14.2, is what RF's output effectively is.
    """
    if not mask.any():
        return mask
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    order = np.argsort(sizes)[::-1]
    keep, run, total = [], 0, sizes.sum()
    for idx in order:
        if sizes[idx] == 0:
            break
        keep.append(idx)
        run += sizes[idx]
        if run >= coverage * total:
            break
    return np.isin(lab, keep)


def _edge_indicator(data, brain, sigma_g=None):
    """exp(-|grad I|^2 / 2 sigma_g^2), averaged over channels.

    sigma_g defaults to the RMS gradient magnitude inside the brain, so the term
    is scale-free and needs no per-dataset tuning -- important, because §11.5 and
    §12.3 both showed hand-set scale parameters do not transfer between datasets.
    """
    g2 = np.zeros(data.shape[:3], np.float32)
    for c in range(data.shape[-1]):
        gx, gy, gz = np.gradient(data[..., c].astype(np.float32))
        g2 += gx * gx + gy * gy + gz * gz
    g2 /= data.shape[-1]
    if sigma_g is None:
        v = g2[brain]
        sigma_g = float(np.sqrt(np.mean(v))) if v.size else 1.0
    sigma_g = max(sigma_g, 1e-6)
    return np.exp(-g2 / (2.0 * sigma_g ** 2)).astype(np.float32)


def crf_refine(prob, data, brain, zooms, n_iter=5, sigma_mm=2.0, weight=1.5,
               eps=1e-6):
    """Edge-aware mean-field refinement. Returns a refined probability volume.

    See the module docstring for why this is not a true dense CRF.
    """
    vox = float(np.mean(zooms[:3]))
    sig = sigma_mm / vox
    p = np.clip(prob.astype(np.float32), eps, 1.0 - eps)
    unary = np.log(p / (1.0 - p))                  # logit of the RF posterior
    g = _edge_indicator(data, brain)
    g = g * brain                                   # never pass messages outside
    gs = ndimage.gaussian_filter(g, sig)

    Q = p.copy()
    for _ in range(n_iter):
        num = ndimage.gaussian_filter(Q * g, sig)
        msg = num / (gs + eps)
        Q = 1.0 / (1.0 + np.exp(-(unary + weight * (2.0 * msg - 1.0))))
        Q *= brain
    return Q.astype(np.float32)


def ablation(prob, data, brain, seg, zooms, evaluate_case, hd95, regions,
             threshold=0.5, coverage=0.95):
    """RF raw -> +largest-CC -> +CRF, scored identically at each step.

    HD95 is computed for whole tumour only: it is the metric the regressions in
    §13.3 showed up on, and computing it for every region at every step would
    triple the cost of the run for numbers nothing depends on.
    """
    wt = np.isin(seg, regions["WT"])
    steps = {}

    raw = (prob >= threshold) & brain
    cc = largest_components(raw, coverage)
    ref = crf_refine(prob, data, brain, zooms)
    crf = largest_components((ref >= threshold) & brain, coverage)

    for name, pred in (("raw", raw), ("cc", cc), ("crf", crf)):
        m = evaluate_case(pred, seg, brain, zooms, regions, with_hd95=False)
        steps[name] = {
            "WT_dice": m["WT_dice"], "TC_dice": m["TC_dice"],
            "ET_dice": m["ET_dice"], "pred_mL": m["pred_mL"],
            "pred_frac_of_brain": m["pred_frac_of_brain"],
            "WT_sens": m["WT_sens"], "WT_spec": m["WT_spec"],
            "WT_vol_ratio": m["WT_vol_ratio"],
            "contralateral_mL": m["contralateral_mL"],
            "contralateral_false_mL": m["contralateral_false_mL"],
            "WT_hd95_mm": (round(hd95(pred, wt, zooms), 2)
                           if pred.any() and wt.any() else float("nan")),
            "n_components": int(ndimage.label(pred)[1]),
        }
    return steps, crf

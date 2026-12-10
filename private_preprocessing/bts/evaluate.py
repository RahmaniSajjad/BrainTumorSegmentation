"""Stage 3 -- overlap metrics against BraTS reference masks.

With ground truth present, leave-one-out is no longer needed: it was a
substitute for Dice on a case that has no reference mask, not a preferred
metric. Dice is the real number.

Regions follow the BraTS 2024 post-treatment definitions, which differ from the
familiar 2021 ones and must not be carried over by habit:

    ET  enhancing tissue                       label 3   (2021: label 4)
    TC  tumour core   = ET + non-enhancing     labels 1,3
    WT  whole tumour  = TC + FLAIR hyperint.   labels 1,2,3

The resection cavity (label 4) is deliberately **excluded from WT**. It is
post-surgical void, not tumour; counting it would inflate both the reference
volume and any prediction that fills it.

Volume is checked before Dice, for the same reason section 6c gives: a
prediction covering the whole brain scores high sensitivity and near-zero
specificity, and looks respectable if only overlap is read.

Contralateral leakage is carried over from section 6c.6. It needs no reference
mask, so it is the one axis on which BraTS and sub-01 can be compared directly.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

REGIONS_2024_PTG = {"ET": (3,), "TC": (1, 3), "WT": (1, 2, 3)}
REGIONS_2021 = {"ET": (4,), "TC": (1, 4), "WT": (1, 2, 4)}


def dice(pred, true):
    d = pred.sum() + true.sum()
    if d == 0:
        return float("nan")          # region absent in both: undefined, not 1.0
    return float(2.0 * (pred & true).sum() / d)


def sensitivity(pred, true):
    return float((pred & true).sum() / true.sum()) if true.sum() else float("nan")


def specificity(pred, true, brain):
    neg = brain & ~true
    return float((neg & ~pred).sum() / neg.sum()) if neg.sum() else float("nan")


def hd95(pred, true, zooms):
    """95th-percentile symmetric surface distance, in mm.

    Computed from the exact Euclidean distance transform of each mask's
    complement, sampled on the other mask's surface. nan if either mask is
    empty -- a distance to an empty set is not 0.
    """
    if not pred.any() or not true.any():
        return float("nan")
    sp = np.asarray(zooms[:3], float)

    def surface(m):
        return m & ~ndimage.binary_erosion(m, ndimage.generate_binary_structure(3, 1))

    sp_surf, tr_surf = surface(pred), surface(true)
    if not sp_surf.any() or not tr_surf.any():
        return float("nan")
    dt_true = ndimage.distance_transform_edt(~tr_surf, sampling=sp)
    dt_pred = ndimage.distance_transform_edt(~sp_surf, sampling=sp)
    d = np.concatenate([dt_true[sp_surf], dt_pred[tr_surf]])
    return float(np.percentile(d, 95))


def evaluate_case(pred_tumour, seg, brain, zooms, regions=None,
                  with_hd95=True) -> dict:
    """Metrics for one case. `pred_tumour` is the binary segmentation.

    `with_hd95=False` skips the surface-distance transforms, which dominate the
    cost. Used by the Stage 4b threshold sweep, where the same case is scored at
    seven thresholds and only overlap and volume are needed.
    """
    regions = regions or REGIONS_2024_PTG
    vox_ml = float(np.prod(zooms[:3])) / 1000
    out = {}

    # Hemisphere split on the reference lesion, matching bts.brats_seeds.
    tumour_true = np.isin(seg, regions["WT"])
    mid = float(np.where(brain)[0].mean())
    tum_i = float(np.where(tumour_true)[0].mean()) if tumour_true.any() else mid
    ii = np.broadcast_to(np.arange(brain.shape[0])[:, None, None], brain.shape)
    ipsi = ((ii > mid) if tum_i > mid else (ii < mid)) & brain
    contra = brain & ~ipsi

    out["brain_mL"] = round(float(brain.sum()) * vox_ml, 1)
    out["pred_mL"] = round(float(pred_tumour.sum()) * vox_ml, 1)
    out["pred_frac_of_brain"] = round(float(pred_tumour.sum()) / max(brain.sum(), 1), 4)

    # Interpretable without ground truth -- the common axis with sub-01.
    out["contralateral_mL"] = round(float((pred_tumour & contra).sum()) * vox_ml, 1)
    out["contralateral_frac_of_healthy_hemi"] = round(
        float((pred_tumour & contra).sum()) / max(contra.sum(), 1), 4)
    # How much of that is genuinely wrong: contralateral tissue with no label.
    out["contralateral_false_mL"] = round(
        float((pred_tumour & contra & ~tumour_true).sum()) * vox_ml, 1)

    for name, labs in regions.items():
        t = np.isin(seg, labs)
        out[f"{name}_true_mL"] = round(float(t.sum()) * vox_ml, 1)
        out[f"{name}_dice"] = round(dice(pred_tumour, t), 4)
        out[f"{name}_sens"] = round(sensitivity(pred_tumour, t), 4)
        out[f"{name}_spec"] = round(specificity(pred_tumour, t, brain), 4)
        out[f"{name}_hd95_mm"] = (round(hd95(pred_tumour, t, zooms), 2)
                                  if (with_hd95 and t.any()) else float("nan"))
        out[f"{name}_vol_ratio"] = (round(float(pred_tumour.sum()) / t.sum(), 3)
                                    if t.sum() else float("nan"))
    return out


def aggregate(rows, keys):
    """Median and IQR. Not mean +/- SD: Dice distributions are skewed and a
    handful of total failures would drag a mean somewhere no case actually is."""
    agg = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            agg[k] = None
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        agg[k] = {"median": round(float(med), 4), "iqr": [round(float(q1), 4),
                                                          round(float(q3), 4)],
                  "n": int(v.size)}
    return agg


# ---------------------------------------------------------------------------
# Run-file I/O with a completion guard.
#
# §14.3 was computed on 17 of 20 condition-B runs because an analysis script read
# `PPB.json` while `run_brats` was still appending to it -- the runner writes
# after every case so a long detached job is never lost, which makes a partial
# file indistinguishable from a finished one. The fix is a sentinel the runner
# only sets on clean exit, and a loader that refuses partial files by default.
# ---------------------------------------------------------------------------

RUNS_SCHEMA_NOTE = ("dict with keys {complete, n_runs, runs}; legacy files are a "
                    "bare list and carry no completion information")


def write_runs(path, rows, complete=False):
    """Write a run file. `complete=True` only on clean exit of the runner."""
    import json as _json
    with open(path, "w") as fh:
        _json.dump({"complete": bool(complete), "n_runs": len(rows),
                    "runs": rows}, fh, indent=2)


def load_runs(path, require_complete=True, allow_legacy=False):
    """Load a run file, refusing partial results.

    Raises unless the file carries `complete: true`. `allow_legacy=True` accepts
    the bare-list format written before the sentinel existed -- use it only for
    archived files whose completeness has been checked another way.
    """
    import json as _json
    with open(path) as fh:
        payload = _json.load(fh)
    if isinstance(payload, list):
        if not allow_legacy:
            raise ValueError(
                f"{path}: legacy list-format run file with no completion sentinel. "
                f"Pass allow_legacy=True only if you have verified it is complete.")
        return payload
    if require_complete and not payload.get("complete"):
        raise ValueError(
            f"{path}: run file is marked incomplete (n_runs={payload.get('n_runs')}). "
            f"The job is still running or died; refusing to analyse a partial file.")
    return payload["runs"]

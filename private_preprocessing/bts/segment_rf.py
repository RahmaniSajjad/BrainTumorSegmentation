"""Stage 4b: Random Forest voxel classifier, as a *test of the mechanism*.

Sections 6c.6 and 12.8 claim the random walker leaks to ~38% of the brain
because diffusion has **no way to abstain**: every voxel must be assigned to one
of the seed classes, so with tumour seeds spread through the lesion and
background seeds in three small spots, the brain gets partitioned roughly by
nearest-seed and a ~40% share is close to forced.

Random Forest is the discriminating experiment. It sees the same seeds, the same
images, the same 10 draws, inside the same harness -- but it emits a **per-voxel
probability**, so it *can* abstain: a voxel unlike any tumour seed simply gets a
low score and falls below threshold. No spatial diffusion, no partition
constraint, no requirement that the classes tile the brain.

  If RF stays bounded  -> the abstention explanation survives, and the leak is a
                          property of unconstrained diffusion specifically.
  If RF also claims    -> the abstention explanation is WRONG. The cause would
  ~38% of brain           then be the supervision being uninformative rather
                          than the algorithm lacking an abstain option, and
                          sections 6c.6 and 12.8 both need revising.

Features, per modality (FLAIR / T1ce / T2 -- no ADC; BraTS lacks it and section
11.2 showed it does not drive the leak):

  intensity, Gaussian sigma 1/2/4 mm, and the contralateral-symmetry difference
  x - mirror(x) about the midline the harness already computes.

Symmetry is included because it is the one feature that encodes "this side does
not match the other side", which is how a radiologist finds a unilateral lesion
and which no intensity threshold captures.

SAMPLE SIZE WARNING, and it is the crux of interpreting any RF result here: the
seeds cover ~1% of the brain, but they lie in **9 spatially clustered regions**
(6 spheres + 3 boxes). Voxels within a 3 mm sphere are almost perfectly
correlated, so the **effective sample size is nearer 9 than the ~15,000 raw
voxels**. Any apparent confidence from the raw count is an illusion, and an RF
trained this way is fitting 9 points in feature space.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

SIGMAS_MM = (1.0, 2.0, 4.0)
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def mirror_axis0(vol, mid):
    """Reflect the volume across the midline index along axis 0.

    Axis 0 is the L-R axis in every dataset here (sub-01 R-first, BraTS L-first);
    only the sign differs, and a reflection is sign-agnostic.
    """
    nx = vol.shape[0]
    idx = np.clip(2 * int(round(mid)) - np.arange(nx), 0, nx - 1)
    return vol[idx]


def build_features(data, brain, zooms):
    """(n_brain_voxels, n_features) plus the feature names.

    `data` is (X, Y, Z, C) already rescaled by the caller, so the features are on
    the same footing as the random walker's graph weights.
    """
    vox = float(np.mean(zooms[:3]))
    mid = float(np.where(brain)[0].mean())
    feats, names = [], []
    for c in range(data.shape[-1]):
        v = data[..., c]
        feats.append(v[brain]); names.append(f"c{c}_raw")
        for s in SIGMAS_MM:
            feats.append(ndimage.gaussian_filter(v, s / vox)[brain])
            names.append(f"c{c}_g{s:g}")
        feats.append((v - mirror_axis0(v, mid))[brain])
        names.append(f"c{c}_symdiff")
    return np.stack(feats, -1).astype(np.float32), names


def fit_predict(data, brain, seeds, zooms, n_estimators=200, random_state=0,
                n_jobs=-1):
    """Train on seed voxels only, score every brain voxel.

    Returns (prob_volume, info). `prob_volume` is P(tumour) inside the brain and
    0 outside. Nothing here sees the ground truth -- only the seeds, exactly as
    the random walker does.
    """
    X, names = build_features(data, brain, zooms)
    sflat = seeds[brain]
    train = sflat > 0
    if len(np.unique(sflat[train])) < 2:
        return None, {"error": "fewer than two seed classes"}

    y = (sflat[train] == 1).astype(np.int8)          # 1 = tumour, 0 = background
    clf = RandomForestClassifier(n_estimators=n_estimators,
                                 random_state=random_state, n_jobs=n_jobs)
    clf.fit(X[train], y)
    p = clf.predict_proba(X)[:, list(clf.classes_).index(1)]

    prob = np.zeros(brain.shape, np.float32)
    prob[brain] = p
    info = {
        "n_features": X.shape[1], "feature_names": names,
        "n_train_voxels": int(train.sum()),
        "n_train_tumour": int((y == 1).sum()),
        "n_train_background": int((y == 0).sum()),
        # See module docstring: 6 spheres + up to 3 boxes, so this is the number
        # that governs, not n_train_voxels.
        "effective_sample_size_note": "~9 spatially clustered regions",
        "feature_importance": dict(zip(names,
                                       [round(float(v), 4)
                                        for v in clf.feature_importances_])),
    }
    return prob, info


def threshold_sweep(prob, brain, seg, zooms, evaluate_case, regions):
    """Dice and fraction-of-brain-claimed at each threshold.

    The sweep is the actual measurement: the question is not "what is RF's Dice"
    but "does RF stay bounded, or does it claim ~38% of the brain the way the
    walker does". Fraction of brain is therefore reported at every threshold.
    """
    out = {}
    for t in THRESHOLDS:
        pred = (prob >= t) & brain
        m = evaluate_case(pred, seg, brain, zooms, regions,
                          with_hd95=False)
        out[f"{t:g}"] = {
            "WT_dice": m["WT_dice"], "TC_dice": m["TC_dice"],
            "ET_dice": m["ET_dice"], "pred_mL": m["pred_mL"],
            "pred_frac_of_brain": m["pred_frac_of_brain"],
            "WT_sens": m["WT_sens"], "WT_spec": m["WT_spec"],
            "contralateral_mL": m["contralateral_mL"],
        }
    return out

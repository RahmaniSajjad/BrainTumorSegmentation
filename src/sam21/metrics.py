"""سنجه‌های نهایی §۱۲ و تحلیل آماری.

معیارها: Dice، IoU، حساسیت، precision، HD95، NSD (tol=2mm)، خطای نسبی حجم،
نرخ failure. تحلیل: bootstrap بیمارمحور (CI 95٪)، paired Wilcoxon (واحد =
بیمار). failure ⇒ Dice=0 و هرگز از میانگین حذف نمی‌شود (§۱۲).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _surface_dist(vol_a: np.ndarray, vol_b: np.ndarray,
                  sampling=(1.0, 1.0, 1.0)):
    """فاصله‌های سطح به سطح (mm) بین دو ماسک باینری — هر دو جهت."""
    def surf(mask):
        if not mask.any():
            return None
        er = ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)
        return mask & ~er
    sa, sb = surf(vol_a), surf(vol_b)
    if sa is None or sb is None:
        return None
    dt_a = ndimage.distance_transform_edt(~sa, sampling=sampling)
    dt_b = ndimage.distance_transform_edt(~sb, sampling=sampling)
    d_ab = dt_b[sa]   # نقاط سطح a تا نزدیک‌ترین سطح b
    d_ba = dt_a[sb]
    return d_ab, d_ba


def hd95(pred: np.ndarray, gt: np.ndarray, sampling=(1.0, 1.0, 1.0)):
    """Hausdorff 95 درصد (mm). ماسک خالی ⇒ None (در تجمیع به‌عنوان failure)."""
    sd = _surface_dist(pred.astype(bool), gt.astype(bool), sampling)
    if sd is None:
        return None
    d_ab, d_ba = sd
    all_d = np.concatenate([d_ab, d_ba])
    return float(np.percentile(all_d, 95)) if len(all_d) else None


def nsd(pred: np.ndarray, gt: np.ndarray, tol_mm: float = 2.0,
        sampling=(1.0, 1.0, 1.0)):
    """Normalized Surface Dice با tolerance (پیش‌فرض ۲mm — §۱۲)."""
    sd = _surface_dist(pred.astype(bool), gt.astype(bool), sampling)
    if sd is None:
        return None
    d_ab, d_ba = sd
    if (len(d_ab) + len(d_ba)) == 0:
        return 1.0
    num = (d_ab <= tol_mm).sum() + (d_ba <= tol_mm).sum()
    den = len(d_ab) + len(d_ba)
    return float(num / den)


def confusion_metrics(pred: np.ndarray, gt: np.ndarray):
    """Metrics under the fixed non-empty-GT contract; no epsilon inflation."""
    p, g = pred.astype(bool), gt.astype(bool)
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    p_n, g_n = int(p.sum()), int(g.sum())
    dice = (2.0 * tp / (p_n + g_n)) if p_n + g_n else 1.0
    iou = (tp / (tp + fp + fn)) if tp + fp + fn else 1.0
    sens = (tp / (tp + fn)) if g_n else None
    prec = (tp / (tp + fp)) if p_n else None
    vol_err = abs(p_n - g_n) / g_n if g_n else None
    return {"dice": float(dice), "iou": float(iou),
            "sensitivity": None if sens is None else float(sens),
            "precision": None if prec is None else float(prec),
            "volume_rel_err": None if vol_err is None else float(vol_err)}

def extent_drift(pred: np.ndarray, gt: np.ndarray,
                 sampling=(1.0, 1.0, 1.0)) -> dict:
    """Expansion outside the axis-aligned physical extent of the GT."""
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() or not g.any():
        return {"drift_outside_extent_frac": None, "drift_max_mm": None}
    gc = np.argwhere(g)
    lo, hi = gc.min(axis=0), gc.max(axis=0)
    inside = np.zeros_like(p, dtype=bool)
    inside[tuple(slice(int(lo[d]), int(hi[d]) + 1) for d in range(3))] = True
    outside = p & ~inside
    frac = float(outside.sum() / p.sum())
    if outside.any():
        oc = np.argwhere(outside)
        low_over = np.maximum(lo[None] - oc, 0)
        high_over = np.maximum(oc - hi[None], 0)
        over = np.maximum(low_over, high_over) * np.asarray(sampling)[None]
        max_mm = float(over.max())
    else:
        max_mm = 0.0
    return {"drift_outside_extent_frac": frac, "drift_max_mm": max_mm}


def full_metrics(pred: np.ndarray, gt: np.ndarray, failed: bool,
                 sampling=(1.0, 1.0, 1.0), nsd_tol: float = 2.0):
    """بسته‌ی کامل §۱۲ برای یک اجرا. failure ⇒ Dice=0 + بقیه None."""
    voxel_ml = float(np.prod(np.asarray(sampling, dtype=float))) / 1000.0
    gt_volume_ml = float(np.asarray(gt, dtype=bool).sum()) * voxel_ml
    if failed or pred is None:
        # The target component is non-empty by construction.  An operational
        # failure is therefore the empty prediction: overlap and sensitivity
        # are zero, precision/HD95/NSD remain undefined.
        return {"dice": 0.0, "iou": 0.0, "sensitivity": 0.0,
                "precision": None, "volume_rel_err": 1.0,
                "pred_volume_ml": 0.0, "gt_volume_ml": gt_volume_ml,
                "hd95": None, "nsd": None,
                "drift_outside_extent_frac": None, "drift_max_mm": None,
                "failed": True}
    cm = confusion_metrics(pred, gt)
    cm["pred_volume_ml"] = float(np.asarray(pred, dtype=bool).sum()) * voxel_ml
    cm["gt_volume_ml"] = gt_volume_ml
    cm["hd95"] = hd95(pred, gt, sampling)
    cm["nsd"] = nsd(pred, gt, nsd_tol, sampling)
    cm.update(extent_drift(pred, gt, sampling))
    cm["failed"] = False
    return cm


def aggregate_records(records: dict, n_boot: int = 10000,
                      seed: int = 42) -> dict:
    """Patient-level summary with failures included and sensitivity without them."""
    usable = {c: r for c, r in records.items() if "dice" in r}
    dice_by_case = {c: float(r["dice"]) for c, r in usable.items()}
    vals = np.asarray(list(dice_by_case.values()), dtype=float)
    ci = bootstrap_ci(vals, n_boot=n_boot, seed=seed) if len(vals) else None
    success = {c: r for c, r in usable.items() if not bool(r.get("failed"))}
    metric_names = ("dice", "iou", "sensitivity", "precision", "volume_rel_err",
                    "pred_volume_ml", "gt_volume_ml", "hd95", "nsd", "drift_outside_extent_frac", "drift_max_mm",
                    "seconds", "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes")

    def desc(source, key):
        x = np.asarray([r[key] for r in source.values()
                        if r.get(key) is not None and np.isfinite(r[key])], float)
        if not len(x):
            return None
        return {"n_total": int(len(source)), "n_defined": int(len(x)),
                "mean": float(x.mean()),
                "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                "median": float(np.median(x)),
                "iqr": [float(np.percentile(x, 25)), float(np.percentile(x, 75))]}

    metric_ci = {}
    # Distance metrics have an explicit undefined-on-failure contract; their
    # CI is therefore computed on the defined patient-level subset only.
    for key in ("dice", "iou", "sensitivity", "precision", "volume_rel_err", "hd95", "nsd"):
        values = np.asarray([r[key] for r in usable.values()
                             if r.get(key) is not None and np.isfinite(r[key])], float)
        ci_key = bootstrap_ci(values, n_boot=n_boot, seed=seed) if len(values) else None
        metric_ci[key] = {"n_total": len(usable), "n_defined": int(len(values)),
                          "estimate": float(values.mean()) if len(values) else None,
                          "ci95_low": ci_key["ci95_lo"] if ci_key else None,
                          "ci95_high": ci_key["ci95_hi"] if ci_key else None}
    failures = np.asarray([float(bool(r.get("failed"))) for r in usable.values()], float)
    fail_ci = bootstrap_ci(failures, n_boot=n_boot, seed=seed) if len(failures) else None
    metric_ci["failure_rate"] = {"n_total": len(usable), "n_defined": len(usable),
        "estimate": float(failures.mean()) if len(failures) else None,
        "ci95_low": fail_ci["ci95_lo"] if fail_ci else None,
        "ci95_high": fail_ci["ci95_hi"] if fail_ci else None}
    return {
        "metric_ci95": metric_ci,
        "n": len(usable),
        "n_failure": int(sum(bool(r.get("failed")) for r in usable.values())),
        "failure_rate": (float(np.mean([bool(r.get("failed"))
                                        for r in usable.values()])) if usable else None),
        "primary_dice_including_failures": {
            "mean": float(vals.mean()) if len(vals) else None,
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "ci95": ([ci["ci95_lo"], ci["ci95_hi"]] if ci else None),
            "bootstrap_n": n_boot,
        },
        "all_cases_including_failures": {k: desc(usable, k) for k in metric_names},
        "defined_cases_only": {k: desc(success, k) for k in metric_names},
        "successful_only_sensitivity": {
            "n": len(success),
            "metrics": {k: desc(success, k) for k in metric_names},
        },
        "per_case_dice": dice_by_case,
    }


# ----------------------------------------------------------------------------
# تحلیل آماری بیمارمحور
# ----------------------------------------------------------------------------

def patient_level(dice_per_prompt: dict) -> dict:
    """dice_per_prompt: {case: [dice prompts]} ⇒ میانگین بیمارمحور (§۱۲:
    ابتدا همه‌ی اجراها در سطح بیمار میانگین — failureها با ۰ داخل‌اند)."""
    per_case = {c: float(np.mean(v)) for c, v in dice_per_prompt.items()}
    vals = np.array(list(per_case.values()))
    return {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "median": float(np.median(vals)), "n": int(len(vals)),
            "per_case": per_case}


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42,
                 stat=np.mean, alpha: float = 0.05):
    """فاصله‌ی اطمینان ۹۵٪ bootstrap بیمارمحور (واحد = بیمار).
    values: آرایه‌ی سنجه در سطح بیمار."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    n = len(values)
    stats = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(stat(values)), "ci95_lo": float(lo),
            "ci95_hi": float(hi), "n_boot": n_boot, "n": int(n)}


def paired_wilcoxon(x: dict, y: dict, alternative: str = "two-sided"):
    """آزمون paired Wilcoxon — واحد تحلیل بیمار (§۱۲).
    x, y: {case: value} روی همان کیس‌ها."""
    from scipy.stats import wilcoxon
    common = sorted(set(x) & set(y))
    a = np.array([x[c] for c in common], dtype=np.float64)
    b = np.array([y[c] for c in common], dtype=np.float64)
    d = a - b
    if np.allclose(d, 0):
        return {"statistic": None, "p": 1.0, "n": len(common),
                "median_diff": 0.0, "note": "all differences zero"}
    res = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
    return {"statistic": float(res.statistic), "p": float(res.pvalue),
            "n": len(common), "median_diff": float(np.median(d))}


def sensitivity_analysis(dice_per_prompt: dict) -> dict:
    """تحلیل چندنقطه‌ای §۱۲ برای زیرمجموعه‌ی ۵۰ کیسی:
    تجمیع درون‌کیسی سپس SD/IQR، دامنه، بدترین، تجزیه‌ی واریانس درون/بین‌کیسی.
    تجزیه‌ی واریانس: SSW = Σᵢ Σⱼ (xᵢⱼ − x̄ᵢ)² ؛ SSB = Σᵢ nᵢ (x̄ᵢ − x̄)² —
    سهم‌ها از مجموع مربعات (نه ترکیب SD/واریانس)."""
    per_case = {c: np.asarray(v, dtype=float) for c, v in dice_per_prompt.items()}
    case_means = np.array([v.mean() for v in per_case.values()])
    n_tot = sum(len(v) for v in per_case.values())
    grand = np.concatenate(list(per_case.values())).mean()
    ssw = float(sum(((v - v.mean()) ** 2).sum() for v in per_case.values()))
    ssb = float(sum(len(v) * (v.mean() - grand) ** 2 for v in per_case.values()))
    sst = ssw + ssb
    within = float(np.mean([v.std(ddof=1) for v in per_case.values() if len(v) > 1]))
    return {"n_cases": len(per_case),
            "mean_of_case_means": float(case_means.mean()),
            "within_case_sd": within,
            "between_case_sd": float(case_means.std(ddof=1)) if len(case_means) > 1 else 0.0,
            "ss_within": ssw, "ss_between": ssb,
            "var_within_share": float(ssw / sst) if sst > 0 else None,
            "var_between_share": float(ssb / sst) if sst > 0 else None,
            "worst_case": float(case_means.min()),
            "range": [float(case_means.min()), float(case_means.max())],
            "per_case_mean": {c: float(v.mean()) for c, v in per_case.items()}}

"""تولید سطرهای جداول فصل ۵ لاتک از artifactهای قفل‌شده.

منابع:
- runs/metrics/frozen_val_merged.json (وضعیت‌های ۱ و ۲ اعتبارسنجی)
- runs/metrics/historical_classic.json (جدول تاریخی، قفل‌شده با PIPELINE.md)

قرارداد: انحراف معیار نمونه‌ای (ddof=1)؛ بازهٔ اطمینان bootstrap بیمارمحور
(۱۰٬۰۰۰ بازنمونه‌گیری، بذر ۴۲، صدکی ۲٫۵/۹۷٫۵). اعداد فارسی با جداکنندهٔ ٫ و
بازه‌ها با دستور \\بازه (براکت‌های جهت‌درست) خروجی داده می‌شوند.
"""
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
MERGED = os.path.join(ROOT, "runs", "metrics", "frozen_val_merged.json")
HIST = os.path.join(ROOT, "runs", "metrics", "historical_classic.json")

FA = str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫")


def fa(x, nd):
    return f"{x:.{nd}f}".translate(FA)


def interval(lo, hi, nd):
    return "\\بازه{" + f"{lo:.{nd}f}".translate(FA) + "،" + f"{hi:.{nd}f}".translate(FA) + "}"


def boot_ci(values, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    n = len(v)
    stats = np.array([v[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def stats_row(pm):
    v = np.array(list(pm.values()))
    lo, hi = boot_ci(v)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)),
        "ci": (lo, hi),
        "n": len(v),
    }


def main():
    m = json.load(open(MERGED))
    pm = m["patient_means"]
    out = []

    out.append("== جدول ۵-۱: عملکرد بر حسب توالی (میانگین سه دید) ==")
    for key, label in [
        ("m_flair", "\\lr{FLAIR}"),
        ("m_t1ce", "\\lr{T1ce}"),
        ("m_t2", "\\lr{T2}"),
        ("m_t1", "\\lr{T1}"),
        ("fusion", "میانگین سادهٔ دوازده نامزد"),
    ]:
        s = stats_row(pm[key])
        out.append(
            f"{label} & \\عدد{{{fa(s['mean'], 4)}}} & \\عدد{{{fa(s['std'], 4)}}} & "
            f"{interval(*s['ci'], 4)} \\\\"
        )

    out.append("")
    out.append("== جدول ۵-۲: بر حسب توالی×دید (ستون آخر: CI بهترین سلول همان سطر) ==")
    views = [("axial", "محوری"), ("coronal", "نیم‌تاج"), ("sagittal", "سهمی")]
    for mod, mlabel in [("flair", "\\lr{FLAIR}"), ("t1ce", "\\lr{T1ce}"),
                        ("t2", "\\lr{T2}"), ("t1", "\\lr{T1}")]:
        cells = []
        best_key, best_mean = None, -1
        for v, _vlabel in views:
            key = f"v_{mod}_{v}"
            s = stats_row(pm[key])
            cells.append(f"\\عدد{{{fa(s['mean'], 4)}}}")
            if s["mean"] > best_mean:
                best_mean, best_key = s["mean"], key
        ci = stats_row(pm[best_key])["ci"]
        out.append(
            f"{mlabel} & " + " & ".join(cells) + f" & {interval(*ci, 4)} \\\\"
        )

    out.append("")
    out.append("== سطرهای پرشدهٔ جدول ۵-۴ (وضعیت‌های ۱ و ۲ برای مقایسه) ==")
    s = stats_row(pm["v_flair_axial"])
    out.append(
        f"بهترین نامزد منفرد (نمودج ثابت) & \\عدد{{{fa(s['mean'], 4)}}} & "
        f"\\عدد{{{fa(s['std'], 4)}}} & {interval(*s['ci'], 4)} \\\\"
    )
    s = stats_row(pm["fusion"])
    out.append(
        f"میانگین سادهٔ دوازده نامزد (نمودج ثابت) & \\عدد{{{fa(s['mean'], 4)}}} & "
        f"\\عدد{{{fa(s['std'], 4)}}} & {interval(*s['ci'], 4)} \\\\"
    )

    out.append("")
    out.append("== جدول ۵-۹: تاریخی (از historical_classic.json) ==")
    h = json.load(open(HIST))
    rows = [
        ("walker_sparse_A", "پرش تصادفی، تنپاشت", 180),
        ("walker_dense_B", "پرش تصادفی، راهنمای متراکم", 18),
        ("rf_sparse_A", "جنگل تصادفی، تنپاشت", 200),
        ("rf_dense_B", "جنگل تصادفی، راهنمای متراکم", 20),
        ("rf_cc_crf_sparse_A", "جنگل تصادفی با مؤلفه و \\lr{CRF}، تنپاشت", 200),
        ("rf_cc_crf_dense_B", "جنگل تصادفی با مؤلفه و \\lr{CRF}، راهنمای متراکم", 20),
    ]
    for key, label, nruns in rows:
        s = h["series"][key]
        d, hd, vr = s["wt_dice"], s["wt_hd95_mm"], s["wt_vol_ratio"]
        out.append(
            f"{label} & \\عدد{{{fa(nruns, 0)}}} & "
            f"\\عدد{{{fa(d['median'], 3)}}} {interval(*d['iqr'], 3)} & "
            f"\\عدد{{{fa(hd['median'], 1)}}} {interval(*hd['iqr'], 1)} & "
            f"\\عدد{{{fa(vr['median'], 2)}}} {interval(*vr['iqr'], 2)} \\\\"
        )

    print("\n".join(out))


if __name__ == "__main__":
    main()

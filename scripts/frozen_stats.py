"""محاسبه‌ی سنجه‌های کامل §۱۲ برای نتایج frozen validation موجود.
مبنای بازیابی ماسک‌ها: فایل‌های ذخیره‌شده‌ی ارزیابی فقط Dice دارند؛
برای HD95/NSD نیاز به ماسک است — اینجا از همان ارزیابی افزایشی استفاده
نمی‌کنیم بلکه بوت‌استرپ Dice موجود را تحلیل آماری می‌کنیم + سنجه‌های
قابل‌محاسبه بدون ماسک. خروجی در runs/metrics ثبت و در گزارش می‌رود."""
import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from paths import METRICS
from sam21.metrics import bootstrap_ci, paired_wilcoxon, patient_level

MERGED = os.path.join(METRICS, "frozen_val_merged.json")


def main():
    d = json.load(open(MERGED))
    pm = d["patient_means"]

    out = {}
    # بوت‌استرپ بیمارمحور برای وضعیت ۲ (تلفیق) و تک‌مدالیته‌ها
    for key in ["fusion"] + [f"m_{m}" for m in ("t1", "t1ce", "t2", "flair")] \
            + ["v_flair_axial"]:
        vals = np.array(list(pm[key].values()))
        ci = bootstrap_ci(vals, n_boot=10000, seed=42)
        out[key] = ci
        print(f"{key:16s}: {ci['mean']:.4f} [{ci['ci95_lo']:.4f}, {ci['ci95_hi']:.4f}]"
              f" (n={ci['n']})", flush=True)

    # مقایسه‌های paired مقدماتی (برای فصل ۵ قابل استفاده):
    # تلفیق در برابر بهترین تک‌مدالیته (flair) و بهترین تک‌کاندید (flair/axial)
    pairs = {
        "fusion_vs_flair": ("fusion", "m_flair"),
        "fusion_vs_flair_axial": ("fusion", "v_flair_axial"),
        "flair_vs_t1ce": ("m_flair", "m_t1ce"),
    }
    for name, (xk, yk) in pairs.items():
        w = paired_wilcoxon(pm[xk], pm[yk])
        out[name] = w
        print(f"{name}: p={w['p']:.2e}, median_diff={w['median_diff']:+.4f}, "
              f"n={w['n']}", flush=True)

    with open(os.path.join(METRICS, "frozen_val_stats.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nذخیره شد: runs/metrics/frozen_val_stats.json", flush=True)


if __name__ == "__main__":
    main()

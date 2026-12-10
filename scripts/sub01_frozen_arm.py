# بازوی تشخیصیِ داوریِ کور sub-01 — SAM 2.1 frozen + تلفیق ساده (§۱۳)
# برچسب: «بازوی تشخیصیِ داوری، قفل‌شده» — این خروجی هرگز در آموزش،
# توقف‌زودهنگام یا انتخاب وضعیت استفاده نمی‌شود (دستور کاربر ۱۴۰۵/۰۶/۲۸).
# ورودی: چهار توالی preproc sub-01 + نقطه‌ی مرکزی = نشانگر tumor_core
# از sub-01_biopsy-labels.json (مختصات ijk مانیفست — خوانده می‌شود، نه ثابت).
# خروجی: ماسک نهایی + حجم احتمال تلفیق + NIfTI + کد ناشناس A/B (seed 42)
# + checksum SHA-256 برای قفل.
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import nibabel as nib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import MODALITIES, VIEWS, RUNS
from sam21.core import load_video_predictor, postprocess
from sam21.runner import CaseRunner, simple_fusion

PRIVATE_ROOT = os.environ.get("BTS_PRIVATE_ROOT", os.path.join(ROOT, "private_data"))
SUB01_PREPROC = os.environ.get("BTS_SUB01_PREPROC", os.path.join(PRIVATE_ROOT, "sub-01", "preproc"))
MARKERS_JSON = os.environ.get("BTS_SUB01_MARKERS", os.path.join(PRIVATE_ROOT, "sub-01", "sub-01_biopsy-labels.json"))
OUT_DIR = os.path.join(RUNS, "predictions", "sub01_frozen_simple")

TAG = ("بازوی تشخیصیِ داوری، قفل‌شده — SAM 2.1 frozen + تلفیق ساده؛ "
       "قابل استفاده فقط در داوری کور §۱۳؛ ممنوع در آموزش/توقف‌زودهنگام/"
       "انتخاب وضعیت")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    markers = json.load(open(MARKERS_JSON))
    tumor_labels = {"tumor_core", "necrosis", "infiltrative_edema", "reactive_edema"}
    cands = [m for m in markers["markers"] if m["label"] in tumor_labels]
    if not cands:
        sys.exit("هیچ نشانگر توموری")
    mk = cands[0]   # tumor_core — خوانده از مانیفست، نه ثابت
    ijk = tuple(int(x) for x in mk["voxel"])
    print(f"[sub01-frozen] نشانگر: id={mk['id']} label={mk['label']} "
          f"ijk={ijk}", flush=True)

    ref = nib.load(os.path.join(SUB01_PREPROC, "sub-01_t1ce.nii.gz"))
    affine, shape = ref.affine, ref.shape

    predictor = load_video_predictor(a.device)   # checkpoint رسمی frozen — بدون تغییر

    t0 = time.time()
    runner = CaseRunner(predictor, SUB01_PREPROC, "sub-01",
                        modalities=MODALITIES, views=VIEWS)
    runner.load()
    cands12 = runner.run_prompt(ijk)
    runner.release()
    t_infer = time.time() - t0

    prob = simple_fusion(cands12)
    mask, fail = postprocess(prob, ijk)

    # ذخیره: ماسک + حجم احتمال
    mask_path = os.path.join(OUT_DIR, "sub01_frozen_simple_mask.nii.gz")
    prob_path = os.path.join(OUT_DIR, "sub01_frozen_simple_prob.nii.gz")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), mask_path)
    nib.save(nib.Nifti1Image(prob.astype(np.float32), affine), prob_path)

    vox_ml = float(abs(np.linalg.det(affine[:3, :3]))) / 1000.0
    vol_ml = float(mask.sum()) * vox_ml
    brain = nib.load(os.path.join(SUB01_PREPROC, "sub-01_brainmask.nii.gz")
                     ).get_fdata() > 0
    brain_ml = float(brain.sum()) * vox_ml

    # کد ناشناس A/B — seed 42 (قاب داوری مضاعف §۱۳)
    rng = np.random.default_rng(42)
    code = "A" if rng.random() < 0.5 else "B"
    blind_path = os.path.join(OUT_DIR, f"sub01_blind_{code}.nii.gz")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), blind_path)

    meta = {
        "tag": TAG,
        "locked": True,
        "marker": {"id": mk["id"], "label": mk["label"], "voxel_ijk": list(ijk),
                   "source": MARKERS_JSON},
        "checkpoint": "sam2.1_hiera_base_plus.pt (رسمی، بدون تغییر/تنظیم)",
        "method": "12 کاندید (۴مدالیته×۳نما) → تلفیق ساده (میانگین) → "
                  "آستانه ۰٫۵ + مؤلفه‌ی ۲۶-متصل حاوی نقطه (§۱۰)",
        "failure_postprocess": bool(fail),
        "mask_volume_ml": round(vol_ml, 2),
        "brain_volume_ml": round(brain_ml, 1),
        "mask_frac_of_brain": round(vol_ml / brain_ml, 4),
        "infer_seconds": round(t_infer, 1),
        "blind_code": code,
        "blind_note": f"این خروجی به‌عنوان خروجی «{code}» به پزشک نشان داده می‌شود؛ "
                      "روش کامل پس از قفل، کد مقابل را می‌گیرد",
        "files": {
            "mask": {"path": mask_path, "sha256": sha256(mask_path),
                     "bytes": os.path.getsize(mask_path)},
            "prob": {"path": prob_path, "sha256": sha256(prob_path),
                     "bytes": os.path.getsize(prob_path)},
            "blind": {"path": blind_path, "sha256": sha256(blind_path),
                      "bytes": os.path.getsize(blind_path)}},
    }
    meta_path = os.path.join(OUT_DIR, "sub01_frozen_simple_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k != "files"},
                     indent=1, ensure_ascii=False), flush=True)
    print(f"[sub01-frozen] DONE ({t_infer:.0f}s) — قفل شد با checksum", flush=True)


if __name__ == "__main__":
    main()

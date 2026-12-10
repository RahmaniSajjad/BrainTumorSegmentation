# ارزیابی frozen (وضعیت‌های ۱ و ۲ نردبان §۱۱) روی مجموعه‌ی مشخص‌شده
# وضعیت ۱: هر مدالیته جدا (از همان خروجی‌های مرکزی؛ انتشار اضافی لازم نیست)
# وضعیت ۲: تلفیق ساده = میانگین ۱۲ کاندید
# خروجی: JSON در بر متریک + NPZ ذخیره‌ی ماسک نهایی هر prompt (اختیاری)
import argparse
import json
import os
import sys
import time

import numpy as np
import nibabel as nib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS, PREDICTIONS, MODALITIES, VIEWS
from sam21.core import load_video_predictor, postprocess, dice_score, wt_and_component
from sam21.runner import CaseRunner, simple_fusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--split", choices=["val", "test", "earlystop"], default="val")
    ap.add_argument("--points-file", default=None,
                    help="فایل بانک نقاط (points_val.json / points_test.json)")
    ap.add_argument("--cases", default=None, help="فایل JSON فهرست کیس‌ها (override)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--main-point-only", action="store_true",
                    help="فقط نقطه‌ی اصلی هر کیس (برای test)؛ پیش‌فرض: همه‌ی نقاط فایل")
    ap.add_argument("--tag", default="frozen")
    ap.add_argument("--weights", default=None,
                    help="چک‌پوینت مدل (پیش‌فرض frozen رسمی؛ برای وضعیت ۳ = lora_merged.pt)")
    ap.add_argument("--save-masks", action="store_true")
    a = ap.parse_args()

    # فهرست کیس‌ها و بانک متناظر با split
    manifest = json.load(open(os.path.join(MANIFEST_DIR, "manifest_v1.json")))
    if a.cases:
        cases = json.load(open(a.cases))
    else:
        cases = (manifest["earlystop_val"] if a.split == "earlystop"
                 else manifest["split"][a.split])
    if a.limit:
        cases = cases[:a.limit]
    points_file = a.points_file or ("points_test.json" if a.split == "test" else "points_val.json")
    bank = json.load(open(os.path.join(MANIFEST_DIR, points_file)))
    if not set(cases) <= set(bank):
        raise SystemExit("selected cases are not covered by the selected point bank")

    out_path = os.path.join(METRICS, f"{a.tag}_{a.split}.json")
    # ازسرگیری: نتایج موجود را بارگذاری کن
    results = {}
    if os.path.exists(out_path):
        results = json.load(open(out_path))
        print(f"[eval] ازسرگیری: {len(results)} نتیجه‌ی موجود", flush=True)

    predictor = load_video_predictor(a.device, weights_path=a.weights)
    t_start = time.time()

    for ci, case in enumerate(cases):
        all_points = bank[case]["points"]
        point_indices = list(range(len(all_points)))
        if a.main_point_only:
            mi = bank[case].get("main_point_idx")
            if mi is None:
                results[case] = {"error": "no main point"}
                continue
            point_indices = [int(mi)]
        expected_identity = [(pi, list(all_points[pi]["ijk"]), all_points[pi]["type"])
                             for pi in point_indices]
        old = results.get(case)
        if old is not None:
            rows = old.get("records", []) if isinstance(old, dict) else []
            observed = [(r.get("point_bank_index"), r.get("point_ijk"), r.get("point_type"))
                        for r in rows]
            if old.get("frozen_schema_version") == 2 and observed == expected_identity:
                continue
            results.pop(case, None)
        pts = [(pi, all_points[pi]) for pi in point_indices]
        seg = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz")).get_fdata().astype(np.uint8)
        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
        runner.load()
        recs = []
        for pi, p in pts:
            ijk = tuple(int(x) for x in p["ijk"])
            gt = wt_and_component(seg, ijk)
            t0 = time.time()
            cands = runner.run_prompt(ijk)
            dt = time.time() - t0
            rec = {"frozen_schema_version": 2, "point_bank_index": int(pi),
                   "point_ijk": [int(x) for x in ijk], "point_type": p["type"],
                   "type": p["type"], "subregion": p["subregion"],
                   "dist_border": p["dist_to_border_mm"], "seconds": dt}
            # وضعیت ۱: تک‌مدالیته (میانگین سه نما) + تک‌نما (میانگین چهار مدالیته)
            for m in MODALITIES:
                f_m = np.mean([cands[m][v] for v in VIEWS], axis=0)
                mask_m, fail_m = postprocess(f_m, ijk)
                rec[f"dice_m_{m}"] = 0.0 if (fail_m or gt is None) else dice_score(mask_m, gt)
                rec[f"fail_m_{m}"] = bool(fail_m)
                for v in VIEWS:
                    mv, fv = postprocess(cands[m][v], ijk)
                    rec[f"dice_v_{m}_{v}"] = 0.0 if (fv or gt is None) else dice_score(mv, gt)
            # وضعیت ۲: تلفیق ساده
            fusion = simple_fusion(cands)
            mask, fail = postprocess(fusion, ijk)
            rec["dice_fusion"] = 0.0 if (fail or gt is None) else dice_score(mask, gt)
            rec["fail_fusion"] = bool(fail)
            if a.save_masks and mask is not None:
                np.savez_compressed(
                    os.path.join(PREDICTIONS, f"{a.tag}_{case}_p{pi}.npz"),
                    mask=mask.astype(np.uint8))
            recs.append(rec)
        runner.release()
        results[case] = {"frozen_schema_version": 2, "n_points": len(recs), "records": recs}
        # نوشتن تدریجی برای مشاهده‌ی زودهنگام (دستور کاربر)
        with open(out_path, "w") as f:
            json.dump(results, f)
        el = time.time() - t_start
        done = len(results)
        print(f"[eval] {ci+1}/{len(cases)} {case}: mean dice fusion = "
              f"{np.mean([r['dice_fusion'] for r in recs]):.4f} "
              f"({el/60:.1f}m, {done} کیس کامل)", flush=True)

    print(f"[eval] DONE — {out_path}")


if __name__ == "__main__":
    main()

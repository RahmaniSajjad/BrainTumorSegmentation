# ساخت manifest و تقسیم ثابت و بانک نقاط — پروتکل §۲ و §۳
#
# خروجی‌ها در runs/manifest/ :
#   manifest_v1.json   — فهرست ۱۲۵۱ کیس با هندسه، WT-آمار، طبقه، زیرمجموعه
#   points_train.json  — بانک ۲۰ نقطه‌ای هر کیس train (۱۰ مرزی + ۱۰ داخلی)
#   points_val.json    — ۲ نقطه‌ی ثابت هر کیس val (۱ مرزی + ۱ داخلی)
#   points_test.json   — بانک ۱۰ نقطه‌ای هر کیس test + نقطه‌ی اصلی انتخابی
#   split_stats.json   — آمار تقسیم، گستره‌ی برشی، پوشش کلیپ ۶۴
#
# همه‌ی انتخاب‌های تصادفی با seed=42 قطعی‌اند.
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import nibabel as nib
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import (BRATS_ROOT, MANIFEST_DIR, MODALITIES, SEED,
                   N_TRAIN, N_VAL, N_TEST, N_EARLYSTOP_VAL, N_MULTIPROMPT_TEST,
                   CLIP_SLICES)

BOUNDARY_MM = 3.0          # تعریف نقطه‌ی مرزی (§۳)
VOXEL_MM = 1.0             # براتس: 1mm همسانگرد


def wt_mask(seg: np.ndarray) -> np.ndarray:
    """اجتماع سه ناحیه -> WT."""
    m = np.zeros(seg.shape, dtype=bool)
    for l in (1, 2, 4):
        m |= (seg == l)
    return m


def validate_case_geometry(case: str) -> dict:
    """Fail closed unless all four modalities and segmentation share BraTS geometry."""
    names = (*MODALITIES, "seg")
    loaded = {}
    for name in names:
        path = os.path.join(BRATS_ROOT, case, f"{case}_{name}.nii.gz")
        if not os.path.isfile(path):
            raise ValueError(f"{case}: missing required NIfTI {name}")
        nii = nib.load(path)
        arr = nii.get_fdata(dtype=np.float32)
        if arr.ndim != 3 or not np.isfinite(arr).all():
            raise ValueError(f"{case}: invalid/non-finite {name} volume")
        loaded[name] = nii
    reference = loaded["seg"]
    ref_shape, ref_affine = reference.shape, reference.affine
    for name, nii in loaded.items():
        if nii.shape != ref_shape or not np.allclose(nii.affine, ref_affine, rtol=0, atol=1e-4):
            raise ValueError(f"{case}: geometry mismatch for {name}")
        if not np.allclose(nii.header.get_zooms()[:3], reference.header.get_zooms()[:3],
                           rtol=0, atol=1e-6):
            raise ValueError(f"{case}: voxel spacing mismatch for {name}")
        if nib.aff2axcodes(nii.affine) != nib.aff2axcodes(ref_affine):
            raise ValueError(f"{case}: orientation mismatch for {name}")
    return {"shape": list(ref_shape), "zooms": [float(x) for x in reference.header.get_zooms()[:3]],
            "orientation": list(nib.aff2axcodes(ref_affine))}


def case_stats(case: str) -> dict:
    """آمار لازم برای طبقه‌بندی تقسیم و manifest."""
    geometry = validate_case_geometry(case)
    seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
    seg = seg_nii.get_fdata().astype(np.uint8)
    zooms = seg_nii.header.get_zooms()[:3]
    wt = wt_mask(seg)

    n_cmp, cmp_sizes, cmp_labels = _components(wt)
    # مؤلفه‌ی هدف برای یک نقطه‌ی فرضی = بزرگ‌ترین مؤلفه برای آمار؛ انتخاب نقطه جداگانه است
    stats = {
        "case": case,
        "shape": geometry["shape"],
        "zooms": geometry["zooms"],
        "orientation": geometry["orientation"],
        "wt_voxels": int(wt.sum()),
        "wt_mL": float(wt.sum() * np.prod(zooms) / 1000.0),
        "has_et": bool((seg == 4).any()),
        "has_ncr": bool((seg == 1).any()),
        "has_ed": bool((seg == 2).any()),
        "n_wt_components": int(n_cmp),
        "largest_component_frac": _largest_component_fraction(cmp_sizes, int(wt.sum())),
        # گستره‌ی برشی WT در سه محور (§۲)
        "wt_extent_slices": _extents(wt),
    }
    return stats


def _components(mask: np.ndarray):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=int))  # 26-متصل
    if n == 0:
        return 0, np.array([]), lab
    sizes = np.bincount(lab.ravel())[1:]
    return n, sizes, lab


def _largest_component_fraction(component_sizes: np.ndarray, total_voxels: int) -> float:
    """سهم بزرگ‌ترین مؤلفه، مستقل از ترتیب برچسب‌گذاری ndimage."""
    if total_voxels <= 0 or len(component_sizes) == 0:
        return 0.0
    return float(np.max(component_sizes) / total_voxels)


def _extents(wt: np.ndarray) -> dict:
    """تعداد برش‌های دارای WT در هر محور + گستره‌ی پیوسته‌ی کمینه-بیشینه.
    حجم براتس (X=i, Y=j, Z=k): محور axial=Z(2)، coronal=Y(1)، sagittal=X(0).
    برای یافتن برش‌های عمود بر محور n باید دو محور فضایی دیگر کاهش یابند."""
    out = {}
    for name, ax in (("axial(k)", 2), ("coronal(j)", 1), ("sagittal(i)", 0)):
        reduce_axes = tuple(i for i in range(wt.ndim) if i != ax)
        any_sl = wt.any(axis=reduce_axes)
        idx = np.flatnonzero(any_sl)
        if len(idx) == 0:
            out[name] = {"n_slices_with_wt": 0, "minmax_span": 0}
        else:
            out[name] = {
                "n_slices_with_wt": int(len(idx)),
                "minmax_span": int(idx[-1] - idx[0] + 1),
            }
    return out


def _centered_clip_component_coverage(
        component: np.ndarray, point_ijk: list[int] | tuple[int, int, int],
        axis: int, clip_slices: int = CLIP_SLICES) -> dict:
    """پوشش واقعی مؤلفه در کلیپ مرکزگذاری‌شده بر prompt.

    بازه دقیقاً با ``build_clip`` یکسان است: برای طول زوج ۶۴، بازه
    ``[t0-32, t0+32)`` است و بخش بیرون حجم padding می‌شود. padding هیچ
    حجم‌دانه‌ای از مؤلفه را اضافه نمی‌کند، پس پوشش از تقاطع این بازه با حجم
    محاسبه می‌شود.
    """
    if component.ndim != 3:
        raise ValueError(f"component must be 3-D, got shape={component.shape}")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2; got {axis}")
    if clip_slices <= 0:
        raise ValueError("clip_slices must be positive")

    total = int(np.count_nonzero(component))
    if total == 0:
        return {"covered_voxel_frac": 0.0, "fully_covered": False,
                "covered_voxels": 0, "component_voxels": 0}

    t0 = int(point_ijk[axis])
    half = clip_slices // 2
    lo = t0 - half
    hi = lo + clip_slices
    lo_c, hi_c = max(0, lo), min(component.shape[axis], hi)

    sl = [slice(None)] * 3
    sl[axis] = slice(lo_c, hi_c)
    covered = int(np.count_nonzero(component[tuple(sl)]))
    return {
        "covered_voxel_frac": float(covered / total),
        "fully_covered": bool(covered == total),
        "covered_voxels": covered,
        "component_voxels": total,
    }


def _centered_clip_axis_counts_coverage(
        axis_counts: np.ndarray, t0: int, clip_slices: int = CLIP_SLICES) -> dict:
    """نسخه کم‌هزینه پوشش کلیپ از شمار حجم‌دانه‌های مؤلفه در هر برش."""
    total = int(np.sum(axis_counts))
    if total == 0:
        return {"covered_voxel_frac": 0.0, "fully_covered": False,
                "covered_voxels": 0, "component_voxels": 0}
    half = clip_slices // 2
    lo = int(t0) - half
    hi = lo + clip_slices
    lo_c, hi_c = max(0, lo), min(len(axis_counts), hi)
    covered = int(np.sum(axis_counts[lo_c:hi_c]))
    return {
        "covered_voxel_frac": float(covered / total),
        "fully_covered": bool(covered == total),
        "covered_voxels": covered,
        "component_voxels": total,
    }


def stratify(all_stats: list[dict]) -> list[str]:
    """سلول طبقه‌بندی: چهارک حجم WT × حضور ET × حضور NCR (§۲)."""
    vols = np.array([s["wt_mL"] for s in all_stats])
    qs = np.quantile(vols, [0.25, 0.5, 0.75])
    cells = []
    for s in all_stats:
        q = 0 if s["wt_mL"] <= qs[0] else 1 if s["wt_mL"] <= qs[1] else 2 if s["wt_mL"] <= qs[2] else 3
        cells.append(f"q{q}_et{int(s['has_et'])}_ncr{int(s['has_ncr'])}")
    return cells


def make_split(all_stats: list[dict]) -> dict:
    """تقسیم بیمارمحور طبقه‌بندی‌شده با seed 42 (§۲)."""
    rng = np.random.default_rng(SEED)
    cells = stratify(all_stats)
    by_cell: dict[str, list[int]] = {}
    for i, c in enumerate(cells):
        by_cell.setdefault(c, []).append(i)

    train_idx, val_idx, test_idx = [], [], []
    for c in sorted(by_cell):
        idx = np.array(by_cell[c])
        rng.shuffle(idx)
        n = len(idx)
        # تخصیص نسبی ۸۷۶/۱۲۵/۲۵۰ (70/10/20) با سرریز به train
        n_val = max(1, round(n * N_VAL / (N_TRAIN + N_VAL + N_TEST)))
        n_test = max(1, round(n * N_TEST / (N_TRAIN + N_VAL + N_TEST)))
        test_idx.extend(idx[:n_test])
        val_idx.extend(idx[n_test:n_test + n_val])
        train_idx.extend(idx[n_test + n_val:])

    # تنظیم دقیق شمار به ۸۷۶/۱۲۵/۲۵۰ با جابه‌جایی از train
    train_idx, val_idx, test_idx = _adjust_counts(train_idx, val_idx, test_idx)

    return {"train": sorted(train_idx), "val": sorted(val_idx), "test": sorted(test_idx),
            "cell_of": cells}


def _adjust_counts(train_idx, val_idx, test_idx):
    diff = N_VAL - len(val_idx)
    if diff > 0:
        mv = train_idx[:diff]; train_idx = train_idx[diff:]; val_idx = val_idx + mv
    elif diff < 0:
        back = val_idx[diff:]; val_idx = val_idx[:diff]; train_idx = train_idx + back
    diff = N_TEST - len(test_idx)
    if diff > 0:
        mv = train_idx[:diff]; train_idx = train_idx[diff:]; test_idx = test_idx + mv
    elif diff < 0:
        back = test_idx[diff:]; test_idx = test_idx[:diff]; train_idx = train_idx + back
    return train_idx, val_idx, test_idx


def pick_point(rng, voxels: np.ndarray, dist: np.ndarray, target_mask: np.ndarray,
               taken: set, want_boundary: bool) -> tuple | None:
    """انتخاب یک نقطه از حجم‌دانه‌های نامزد با قید مرزی/داخلی و ناحیه (§۳)."""
    cand = target_mask & (~np.isin(np.arange(len(voxels)), list(taken)) if False else True)
    idxs = np.where(target_mask)[0]
    if len(idxs) == 0:
        return None
    # فیلتر فاصله
    if want_boundary:
        sel = idxs[dist[idxs] <= BOUNDARY_MM]
    else:
        sel = idxs[dist[idxs] > BOUNDARY_MM]
    if len(sel) == 0:
        # عقب‌نشینی: استفاده از گروه مقابل اگر این گروه خالی است (ثبت در manifest)
        sel = idxs[dist[idxs] <= BOUNDARY_MM] if not want_boundary else idxs[dist[idxs] > BOUNDARY_MM]
        if len(sel) == 0:
            return None
    # فیلتر تکراری‌نبودن
    sel = np.array([i for i in sel if i not in taken])
    if len(sel) == 0:
        return None
    i = int(sel[rng.integers(len(sel))])
    taken.add(i)
    return i


def build_point_bank(case: str, n_boundary: int, n_inner: int, rng) -> dict | None:
    """بانک نقاط یک کیس: توزیع متوازن میان زیرناحیه‌ها (ET/NCR/ED) درون قید مرزی/داخلی.
    نمونه‌گیری از کل WT (همه‌ی مؤلفه‌های ۲۶-متصل) انجام می‌شود تا با تعریف هدف
    «مؤلفه‌ی حاوی نقطه» هم‌خوان باشد — یعنی نقاط ممکن است در مؤلفه‌های کوچک
    (تک‌کانونی) هم بیفتند و مرجع ارزیابی همان مؤلفه‌ی حاوی نقطه خواهد بود.
    فاصله از مرز با EDT روی کل WT محاسبه می‌شود (مؤلفه‌های مجزا از هم جدا هستند،
    پس EDT هر مؤلفه مستقل محاسبه می‌شود)."""
    seg_nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz"))
    seg = seg_nii.get_fdata().astype(np.uint8)
    zooms = seg_nii.header.get_zooms()[:3]
    wt = wt_mask(seg)
    if wt.sum() == 0:
        return None

    comp = wt  # نمونه‌گیری از کل WT

    # فاصله از مرز WT (بر حسب میلی‌متر، با اندازه‌ی حجم‌دانه‌ی واقعی)
    dist_mm = ndimage.distance_transform_edt(comp, sampling=zooms)

    subregions = {}
    for l, name in ((4, "ET"), (1, "NCR"), (2, "ED")):
        m = (seg == l) & comp
        if m.sum() > 0:
            subregions[name] = m

    points = []
    diagnostics = {
        "region_to_component_fallback_attempts": 0,
        "region_to_component_fallback_successes": 0,
        "boundary_shortage": 0,
        "inner_shortage": 0,
    }
    # برنامه‌ی ناحیه‌ای متوازن
    def sample_group(want_boundary: bool, count: int, tag: str):
        region_names = _rotated_region_names(subregions, case, tag) or [None]
        got = 0
        attempts = 0
        # چرخش ناحیه‌ها برای توازن
        ri = 0
        while got < count and attempts < count * 200:
            attempts += 1
            rname = region_names[ri % len(region_names)]
            ri += 1
            rm = subregions.get(rname) if rname else comp
            if rm is None:
                continue
            if want_boundary:
                cand = rm & (dist_mm <= BOUNDARY_MM)
            else:
                cand = rm & (dist_mm > BOUNDARY_MM)
            idxs = np.flatnonzero(cand)
            if len(idxs) == 0:
                # عقب‌نشینی به کل مؤلفه با همان قید فاصله؛ هر رخداد ثبت می‌شود.
                diagnostics["region_to_component_fallback_attempts"] += 1
                cand = comp & ((dist_mm <= BOUNDARY_MM) if want_boundary else (dist_mm > BOUNDARY_MM))
                idxs = np.flatnonzero(cand)
                if len(idxs) == 0:
                    continue
                diagnostics["region_to_component_fallback_successes"] += 1
            v = idxs[rng.integers(len(idxs))]
            vox = np.unravel_index(int(v), seg.shape)
            actual_subregion = {4: "ET", 1: "NCR", 2: "ED"}.get(int(seg[vox]))
            if actual_subregion is None:
                raise RuntimeError(f"sampled point outside labeled WT: {case}, {vox}")
            pts = {"ijk": [int(x) for x in vox], "world": None,
                   "subregion": actual_subregion,
                   "dist_to_border_mm": float(dist_mm[vox]),
                   "type": "boundary" if want_boundary else "inner"}
            # مختصات فیزیکی
            world = seg_nii.affine @ np.array([vox[0], vox[1], vox[2], 1.0])
            pts["world"] = [float(x) for x in world[:3]]
            if any(p["ijk"] == pts["ijk"] for p in points):
                continue
            points.append(pts)
            got += 1
        return got

    got_b = sample_group(True, n_boundary, "boundary")
    got_i = sample_group(False, n_inner, "inner")
    diagnostics["boundary_shortage"] = int(n_boundary - got_b)
    diagnostics["inner_shortage"] = int(n_inner - got_i)
    diagnostics["fallback_used"] = bool(diagnostics["region_to_component_fallback_attempts"])
    return {"case": case, "points": points,
            "n_boundary_ok": got_b, "n_inner_ok": got_i,
            "n_requested": [n_boundary, n_inner],
            "sampling_diagnostics": diagnostics}


def _hamilton_allocate(by_cell: dict[str, list[int]], target: int) -> dict[str, int]:
    """Exact deterministic minimum-one + Hamilton allocation when feasible."""
    total = sum(len(values) for values in by_cell.values())
    if target < 0 or target > total:
        raise ValueError(f"invalid allocation target={target}, population={total}")
    cells = sorted(by_cell)
    # The registered protocol requires representation of every nonempty stratum
    # whenever the target size permits it.
    allocation = {cell: (1 if target >= len(cells) else 0) for cell in cells}
    remaining = target - sum(allocation.values())
    if remaining <= 0:
        return allocation
    capacities = {cell: len(by_cell[cell]) - allocation[cell] for cell in cells}
    capacity_total = sum(capacities.values())
    quotas = {cell: capacities[cell] * remaining / capacity_total for cell in cells}
    extra = {cell: int(np.floor(quotas[cell])) for cell in cells}
    left = remaining - sum(extra.values())
    for cell in sorted(cells, key=lambda c: (-(quotas[c] - extra[c]), c))[:left]:
        extra[cell] += 1
    for cell in cells:
        allocation[cell] += extra[cell]
    if sum(allocation.values()) != target or any(allocation[c] > len(by_cell[c]) for c in cells):
        raise AssertionError("Hamilton allocation is invalid")
    return allocation

def _stratified_subset(by_cell: dict[str, list[int]], target: int, seed_tag: str) -> list[int]:
    """Select an exact, deterministic Hamilton-allocated stratified subset."""
    allocation = _hamilton_allocate(by_cell, target)
    selected = []
    for cell in sorted(by_cell):
        ordered = sorted(by_cell[cell], key=lambda i: hashlib.sha256(
            f"{SEED}|{seed_tag}|{cell}|{i}".encode()).digest())
        selected.extend(ordered[:allocation[cell]])
    if len(selected) != target or len(set(selected)) != target:
        raise AssertionError("stratified subset is not unique/exact")
    return sorted(selected)


def _rotated_region_names(subregions: dict, case: str, point_group: str) -> list[str]:
    """Deterministically rotate ET/NCR/ED to prevent ET-first sampling bias."""
    names = sorted(subregions)
    if not names:
        return []
    offset = int.from_bytes(hashlib.sha256(
        f"{SEED}|{case}|{point_group}".encode()).digest()[:8], "big") % len(names)
    return names[offset:] + names[:offset]


def sha_case_point(case: str, k: int = 5) -> int:
    """انتخاب قطعی نقطه‌ی اصلی test: SHA-256(case_id|42) mod 5 (§۳)."""
    h = hashlib.sha256(f"{case}|42".encode()).digest()
    return int.from_bytes(h[:8], "big") % k


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["stats", "points", "all"], default="all")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    cases = sorted(d for d in os.listdir(BRATS_ROOT)
                   if d.startswith("BraTS2021_") and os.path.isdir(os.path.join(BRATS_ROOT, d)))
    print(f"[manifest] n_cases = {len(cases)}")

    # ---- مرحله ۱: آمار + هندسه ----
    stats_path = os.path.join(MANIFEST_DIR, "case_stats.json")
    if a.phase in ("stats", "all") or not os.path.exists(stats_path):
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            all_stats = list(ex.map(case_stats, cases, chunksize=8))
        with open(stats_path, "w") as f:
            json.dump(all_stats, f)
        print(f"[manifest] case_stats written ({len(all_stats)})")
    else:
        all_stats = json.load(open(stats_path))

    # ---- مرحله ۲: تقسیم ----
    split = make_split(all_stats)
    # صحت‌سنجی
    assert len(set(split["train"]) & set(split["val"])) == 0
    assert len(set(split["train"]) & set(split["test"])) == 0
    assert len(set(split["val"]) & set(split["test"])) == 0
    assert (len(split["train"]), len(split["val"]), len(split["test"])) == (N_TRAIN, N_VAL, N_TEST), \
        (len(split["train"]), len(split["val"]), len(split["test"]))

    # ---- زیرمجموعه‌های قفل‌شده ----
    rng = np.random.default_rng(SEED)
    val_idx = split["val"]
    # ۴۰ کیس توقف زودهنگام: طبقه‌بندی‌شده از val
    cells_val = [split["cell_of"][i] for i in val_idx]
    by_cell = {}
    for i, c in zip(val_idx, cells_val):
        by_cell.setdefault(c, []).append(i)
    earlystop = _stratified_subset(by_cell, N_EARLYSTOP_VAL, "earlystop_val")

    # ۵۰ کیس تحلیل چندنقطه‌ای: طبقه‌بندی‌شده از test (چهارک حجم + چندکانونی + زیرناحیه)
    test_idx = split["test"]
    def cell50(i):
        s = all_stats[i]
        multi = "multi" if s["n_wt_components"] > 1 else "uni"
        return f"{split['cell_of'][i]}_{multi}"
    by_cell = {}
    for i in test_idx:
        by_cell.setdefault(cell50(i), []).append(i)
    multiprompt = _stratified_subset(by_cell, N_MULTIPROMPT_TEST, "multiprompt_test")

    # ---- مرحله ۳: بانک نقاط ----
    # در اجرای stats-only بانک‌های موجود فقط خوانده می‌شوند تا آمار پوشش کلیپ
    # بازتولید شود؛ خود فایل‌های بانک بازنویسی نمی‌شوند.
    banks = None
    if a.phase in ("points", "all"):
        from concurrent.futures import ProcessPoolExecutor
        banks = {}
        for name, idxs, nb, ni in (("train", split["train"], 10, 10),
                                    ("val", split["val"], 1, 1),
                                    ("test", split["test"], 5, 5)):
            out_path = os.path.join(MANIFEST_DIR, f"points_{name}.json")
            banks[name] = {}
            print(f"[points] {name}: {len(idxs)} cases, bank {nb}+{ni}")
            args = [(cases[i], nb, ni, SEED * 1000003 + i, i) for i in idxs]
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(_bank_one, args, chunksize=4))
            for i, r in zip(idxs, res):
                banks[name][cases[i]] = r
            with open(out_path, "w") as f:
                json.dump(banks[name], f)
        # تخصیص گروه مرزی/داخلی برای نقطه‌ی اصلی test (§۳): درون هر سلول یک‌درمیان
        _assign_main_test_points(banks["test"], split, all_stats, cases)
    else:
        bank_paths = {name: os.path.join(MANIFEST_DIR, f"points_{name}.json")
                      for name in ("train", "val", "test")}
        if all(os.path.exists(path) for path in bank_paths.values()):
            banks = {name: json.load(open(path)) for name, path in bank_paths.items()}

    # ---- مرحله ۴: آمار نهایی ----
    fallback_summary = None
    if banks is not None:
        fallback_summary = {}
        for name, bank in banks.items():
            records = [entry.get("sampling_diagnostics", {}) for entry in bank.values() if entry]
            fallback_summary[name] = {
                "n_cases": len(records),
                "n_cases_with_fallback": int(sum(bool(r.get("fallback_used")) for r in records)),
                "region_to_component_fallback_attempts": int(sum(r.get("region_to_component_fallback_attempts", 0) for r in records)),
                "region_to_component_fallback_successes": int(sum(r.get("region_to_component_fallback_successes", 0) for r in records)),
                "boundary_shortage": int(sum(r.get("boundary_shortage", 0) for r in records)),
                "inner_shortage": int(sum(r.get("inner_shortage", 0) for r in records)),
                "main_point_fallback_cases": int(sum(bool(e.get("main_point_fallback_used")) for e in bank.values() if e)),
            }
    out = {
        "version": 1,
        "seed": SEED,
        "n_cases": len(cases),
        "split": {k: [cases[i] for i in v] for k, v in
                  (("train", split["train"]), ("val", split["val"]), ("test", split["test"]))},
        "earlystop_val": [cases[i] for i in earlystop],
        "multiprompt_test": [cases[i] for i in multiprompt],
        "n_files_ok": True,
        "point_bank_generation": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "global_seed": SEED,
            "per_case_seed_formula": "global_seed * 1000003 + sorted_global_case_index",
            "case_order": "lexicographically sorted BraTS case identifiers",
            "draw_order": "all boundary points, then all inner points; ET/NCR/ED round-robin when available",
            "deterministic": True,
            "fallback_summary": fallback_summary,
        },
    }
    with open(os.path.join(MANIFEST_DIR, "manifest_v1.json"), "w") as f:
        json.dump(out, f)

    # split_stats: گستره‌ی برشی و پوشش کلیپ ۶۴ (§۲)
    _write_split_stats(all_stats, split, cases, banks)
    print("[manifest] DONE")

def _bank_one(args):
    case, nb, ni, sampling_seed, global_case_index = args
    r = build_point_bank(case, nb, ni, np.random.default_rng(sampling_seed))
    if r is not None:
        r["sampling_trace"] = {
            "rng": "numpy.random.Generator(PCG64)",
            "sampling_seed": int(sampling_seed),
            "global_case_index": int(global_case_index),
            "point_sequence": "list index; all boundary points followed by all inner points",
            "fallback": r["sampling_diagnostics"],
        }
    return r


def _assign_main_test_points(banks_test: dict, split, all_stats, cases):
    """برای هر کیس test: درون سلول طبقه‌بندی، یک‌درمیان مرزی/داخلی؛ سپس SHA mod 5 از ۵ نامزد گروه (§۳)."""
    rng = np.random.default_rng(SEED)
    cell_of = split["cell_of"]
    test_idx = split["test"]
    by_cell = {}
    for i in test_idx:
        by_cell.setdefault(cell_of[i], []).append(i)
    for c in sorted(by_cell):
        ii = list(by_cell[c])
        rng.shuffle(ii)
        for pos, i in enumerate(ii):
            case = cases[i]
            pts = banks_test[case]["points"]
            want_boundary = (pos % 2 == 0)
            grp = [p for p in pts if p["type"] == ("boundary" if want_boundary else "inner")]
            main_point_fallback = False
            if not grp:  # عقب‌نشینی گروه اصلی آزمون؛ صریحاً در سیاهه ثبت می‌شود.
                main_point_fallback = True
                grp = [p for p in pts if p["type"] != ("boundary" if want_boundary else "inner")]
                want_boundary = not want_boundary
            k = sha_case_point(case) % max(1, len(grp))
            banks_test[case]["main_point_idx"] = pts.index(grp[k]) if grp else None
            banks_test[case]["main_point_type"] = "boundary" if want_boundary else "inner"
            banks_test[case]["main_point_fallback_used"] = main_point_fallback
            banks_test[case]["sampling_trace"]["main_point_fallback_used"] = main_point_fallback
    with open(os.path.join(MANIFEST_DIR, "points_test.json"), "w") as f:
        json.dump(banks_test, f)


def _summarize_clip_coverage(records: list[dict]) -> dict:
    """خلاصه بیمار/نقطه‌محور پوشش کلیپ برای یک دید."""
    fractions = np.asarray([r["covered_voxel_frac"] for r in records], dtype=float)
    fully = np.asarray([r["fully_covered"] for r in records], dtype=bool)
    if len(records) == 0:
        return {
            "n_points": 0,
            "fully_covered_frac": None,
            "not_fully_covered_frac": None,
            "covered_voxel_frac": {"mean": None, "median": None, "iqr": [None, None], "min": None},
        }
    return {
        "n_points": int(len(records)),
        "fully_covered_frac": float(np.mean(fully)),
        "not_fully_covered_frac": float(np.mean(~fully)),
        "covered_voxel_frac": {
            "mean": float(np.mean(fractions)),
            "median": float(np.median(fractions)),
            "iqr": [float(np.percentile(fractions, 25)), float(np.percentile(fractions, 75))],
            "min": float(np.min(fractions)),
        },
    }


def _clip_coverage_for_bank(bank: dict) -> dict:
    """پوشش مؤلفه ۲۶-متصل حاوی هر نقطه در هر سه دید.

    هر segmentation فقط یک بار خوانده/برچسب‌گذاری می‌شود. نقاطی که بیرون WT
    باشند به‌جای حذف خاموش، خطای صریح ایجاد می‌کنند تا آمار خوش‌بینانه نشود.
    """
    views = {"axial(k)": 2, "coronal(j)": 1, "sagittal(i)": 0}
    records = {view: [] for view in views}
    n_cases = 0
    n_points = 0
    for case, entry in bank.items():
        seg_path = os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz")
        seg = nib.load(seg_path).get_fdata().astype(np.uint8)
        wt = wt_mask(seg)
        _, _, labels = _components(wt)
        n_cases += 1
        point_labels = []
        for point in entry["points"]:
            ijk = tuple(int(x) for x in point["ijk"])
            label = int(labels[ijk])
            if label <= 0:
                raise ValueError(f"point outside WT: case={case}, ijk={ijk}")
            point_labels.append((point, ijk, label))

        # هر مؤلفه فقط یک بار به مختصات پراکنده تبدیل می‌شود. از آن پس پوشش
        # هر نقطه/دید با جمع حداکثر ۶۴ شمار برشی محاسبه می‌شود.
        counts_by_label = {}
        for label in sorted({label for _, _, label in point_labels}):
            coords = np.nonzero(labels == label)
            counts_by_label[label] = {
                axis: np.bincount(coords[axis], minlength=labels.shape[axis])
                for axis in (0, 1, 2)
            }
        for point, ijk, label in point_labels:
            n_points += 1
            for view, axis in views.items():
                records[view].append(
                    _centered_clip_axis_counts_coverage(
                        counts_by_label[label][axis], ijk[axis], CLIP_SLICES
                    )
                )
    return {
        "n_cases": n_cases,
        "n_points": n_points,
        "target": "26-connected WT component containing the prompt",
        "clip_definition": f"{CLIP_SLICES} slices centered on prompt; identical to build_clip",
        "by_view": {view: _summarize_clip_coverage(rec) for view, rec in records.items()},
    }


def _write_split_stats(all_stats, split, cases, banks):
    out = {}
    for name, idxs in (("train", split["train"]), ("val", split["val"]), ("test", split["test"])):
        ss = [all_stats[i] for i in idxs]
        vols = np.array([s["wt_mL"] for s in ss])
        spans = {ax: np.array([s["wt_extent_slices"][ax]["minmax_span"] for s in ss])
                 for ax in ("axial(k)", "coronal(j)", "sagittal(i)")}
        out[name] = {
            "n": len(ss),
            "wt_mL": {"median": float(np.median(vols)), "iqr": [float(np.percentile(vols, 25)), float(np.percentile(vols, 75))]},
            "has_et_frac": float(np.mean([s["has_et"] for s in ss])),
            "has_ncr_frac": float(np.mean([s["has_ncr"] for s in ss])),
            "multifocal_frac": float(np.mean([s["n_wt_components"] > 1 for s in ss])),
            "span_gt64_frac": {ax: float(np.mean(spans[ax] > CLIP_SLICES)) for ax in spans},
            "span_median": {ax: float(np.median(spans[ax])) for ax in spans},
        }

    # آمار دقیق تنها برای splitهایی محاسبه می‌شود که کلیپ LoRA از بانک آن‌ها
    # استفاده می‌کند. این آمار بر مؤلفه هدف هر نقطه است، نه کل WT کیس.
    if banks:
        out["clip64_coverage"] = {
            name: _clip_coverage_for_bank(banks[name])
            for name in ("train", "val") if name in banks
        }
    with open(os.path.join(MANIFEST_DIR, "split_stats.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

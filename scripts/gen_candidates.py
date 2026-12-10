# تولید و ذخیره‌ی کاندیدهای ۱۲گانه (فاز ۵) — ورودی تلفیق یادگربتنی §۷
# هر prompt: ۱۲ حجم احتمال (۴ مدالیته × ۳ نما) + فراداده، به‌صورت NPZ
# با قرارداد دقیق float32 در runs/candidates/<split>/<case>/<prompt_idx>.npz
# پیوست‌بودن (دستور کاربر): هر prompt بلافاصله با flush نوشته می‌شود؛
# ازسرگیری: promptهای موجود رد می‌شوند (فایل ایندکس JSON افزایشی).
import argparse
import fcntl
import json
import os
import sys
import time

import numpy as np
import nibabel as nib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import (ROOT, BRATS_ROOT, MANIFEST_DIR, CANDIDATES, METRICS,
                   MODALITIES, VIEWS)
from sam21.core import load_video_predictor
from sam21.runner import CaseRunner
from sam21.fusion_inputs import select_boundary_inner_indices, QUALITY_KEY
from sam21.provenance import write_runtime_record, file_sha256, source_sha256


def _valid_candidate(path, expected_point, expected_bank_index=None,
                     expected_checkpoint_sha=None, expected_source_sha=None):
    """Validate a complete schema-v2 packet; the index is never authoritative."""
    try:
        with np.load(path, allow_pickle=False) as packet:
            required = {"candidate_schema_version", "probs", QUALITY_KEY, "ijk",
                        "bank_index", "views", "mods"}
            if required - set(packet.files):
                return False
            probs = packet["probs"]
            quality = packet[QUALITY_KEY]
            identity = json.loads(str(packet["artifact_identity"].item()))
            return (int(packet["candidate_schema_version"]) == 3
                    and identity.get("checkpoint_sha256") == expected_checkpoint_sha
                    and identity.get("source_sha256") == expected_source_sha
                    and probs.ndim == 5 and probs.shape[:2] == (4, 3)
                    and np.isfinite(probs).all()
                    and np.all((probs >= 0) & (probs <= 1))
                    and quality.shape == (4, 3)
                    and np.isfinite(quality).all()
                    and tuple(int(x) for x in packet["ijk"]) == expected_point
                    and (expected_bank_index is None or
                         int(packet["bank_index"]) == int(expected_bank_index))
                    and tuple(str(x) for x in packet["views"].tolist()) == tuple(VIEWS)
                    and tuple(str(x) for x in packet["mods"].tolist()) == tuple(MODALITIES))
    except Exception:
        return False


def _merge_index(idx_path, case, point_idx):
    """Concurrency-safe convenience index; packets remain the source of truth."""
    lock_path = idx_path + ".lock"
    with open(lock_path, "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            try:
                with open(idx_path) as handle:
                    current = json.load(handle)
            except Exception:
                current = {}
            current.setdefault(case, [])
            current[case] = sorted(set(current[case]) | {int(point_idx)})
            tmp = idx_path + f".tmp.{os.getpid()}"
            with open(tmp, "w") as handle:
                json.dump(current, handle, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, idx_path)
            return current
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--n-points", type=int, default=None,
                    help="شمار نقاط هر کیس (train=۲ طبق §۸؛ پیش‌فرض: همه)")
    ap.add_argument("--points-file", default=None)
    ap.add_argument("--cases", default=None, help="فایل JSON فهرست کیس (چانک)")
    ap.add_argument("--main-point-only", action="store_true")
    ap.add_argument("--tag", default=None, help="پسوند پوشه (مثلاً lora برای مدل آموزش‌دیده)")
    ap.add_argument("--weights", default=None, help="چک‌پوینت مدل (پیش‌فرض frozen رسمی)")
    a = ap.parse_args()

    split = a.split
    points_file = a.points_file or f"points_{split}.json"
    tag = a.tag or "frozen"
    if a.cases:
        cases = json.load(open(a.cases))
    else:
        m = json.load(open(os.path.join(MANIFEST_DIR, "manifest_v1.json")))
        cases = m["split"][split] if split != "earlystop" else m["earlystop_val"]
    bank = json.load(open(os.path.join(MANIFEST_DIR, points_file)))

    out_root = os.path.join(CANDIDATES, f"{tag}_{split}")
    os.makedirs(out_root, exist_ok=True)
    provenance_name = os.path.splitext(os.path.basename(a.cases))[0] if a.cases else "all"
    provenance_name += "_" + a.device.replace(":", "-")
    write_runtime_record(
        os.path.join(out_root, "provenance", provenance_name + ".json"),
        ROOT, args=a,
        extra={"artifact": "candidate_packets", "candidate_schema_version": 3})
    idx_path = os.path.join(out_root, "index.json")
    index = {}   # case -> [prompt_idcs done]
    if os.path.exists(idx_path):
        try:
            index = json.load(open(idx_path))
        except Exception:
            index = {}

    checkpoint_path = a.weights or None
    checkpoint_sha = file_sha256(checkpoint_path) if checkpoint_path else None
    if checkpoint_path and checkpoint_sha is None:
        raise SystemExit(f"cannot hash checkpoint: {checkpoint_path}")
    source_hash = source_sha256(ROOT)
    predictor = load_video_predictor(a.device, weights_path=a.weights)
    t0 = time.time()
    n_new = 0
    for ci, case in enumerate(cases):
        pts = bank[case]["points"]
        if a.main_point_only:
            mi = bank[case].get("main_point_idx")
            if mi is None:
                continue
            pts_idcs = [mi]
        elif split in ("train", "val") and a.n_points == 2:
            # Protocol-fixed pair: one boundary and one inner point.  Preserve
            # original bank indices in filenames (normally p00 and p10).
            pts_idcs = list(select_boundary_inner_indices(bank[case]))
        elif a.n_points:
            pts_idcs = list(range(min(a.n_points, len(pts))))
        else:
            pts_idcs = list(range(len(pts)))
        case_dir = os.path.join(out_root, case)
        os.makedirs(case_dir, exist_ok=True)
        # Never trust a stale index blindly.  Legacy packets without genuine
        # SAM quality, malformed packets, or packets for another point are
        # regenerated atomically.
        valid_done = set()
        for pi in pts_idcs:
            existing = os.path.join(case_dir, f"p{pi:02d}.npz")
            if _valid_candidate(existing, tuple(int(x) for x in pts[pi]["ijk"]), pi,
                                checkpoint_sha, source_hash):
                valid_done.add(pi)
        done = valid_done
        index[case] = sorted(done)
        todo = [i for i in pts_idcs if i not in done]
        if not todo:
            continue
        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
        runner.load()
        case_started = time.time()
        prompt_points = [tuple(pts[pi]["ijk"]) for pi in todo]
        candidate_list, quality_list = runner.run_prompts(
            prompt_points, return_quality=True)
        for pi, ijk, cands, quality in zip(
                todo, prompt_points, candidate_list, quality_list):
            p = pts[pi]
            arr = np.stack([np.stack([cands[m][v] for v in VIEWS], axis=0)
                            for m in MODALITIES], axis=0).astype(np.float32)
            quality_arr = np.asarray([[quality[m][v] for v in VIEWS]
                                      for m in MODALITIES], dtype=np.float32)
            if quality_arr.shape != (4, 3) or not np.isfinite(quality_arr).all():
                raise RuntimeError(f"invalid genuine SAM quality: {quality_arr}")
            npz = os.path.join(case_dir, f"p{pi:02d}.npz")
            # نوشتن اتمیک: ابتدا tmp سپس rename (فایل نیمه‌نوشته هرگز خوانده نمی‌شود)
            np.savez_compressed(
                npz + ".tmp.npz", probs=arr, sam_quality=quality_arr,
                ijk=np.array(ijk), views=np.array(VIEWS), mods=np.array(MODALITIES),
                point_type=np.asarray(p.get("type", "unknown")),
                bank_index=np.asarray(pi, dtype=np.int16),
                artifact_identity=np.asarray(json.dumps({
                    "case_id": case, "split": split, "bank_index": int(pi),
                    "ijk": [int(x) for x in ijk], "point_type": p.get("type"),
                    "checkpoint_sha256": checkpoint_sha, "source_sha256": source_hash,
                    "geometry_shape": list(arr.shape[-3:]),
                }, sort_keys=True)),
                candidate_schema_version=np.asarray(3, dtype=np.int16))
            os.replace(npz + ".tmp.npz", npz)
            index = _merge_index(idx_path, case, pi)
            n_new += 1
            el = time.time() - case_started
            print(f"[cand] {ci+1}/{len(cases)} {case} p{pi}: case_elapsed={el:.1f}s "
                  f"({n_new} جدید، مجموع {sum(len(v) for v in index.values())})",
                  flush=True)
        runner.release()
    print(f"[cand] DONE — {n_new} prompt جدید در {out_root} "
          f"({(time.time()-t0)/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()

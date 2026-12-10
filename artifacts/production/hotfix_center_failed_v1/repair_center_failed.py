#!/usr/bin/env python3
"""Deterministic, external repair for center_failed stability packets.

Raw Stage-03 packets remain immutable.  The derived bundle contains symlinks
for unchanged packets and atomic rewritten packets only where center_failed is
true.  No source-tree file or upstream artifact is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HOTFIX = Path(__file__).resolve().parent
MODALITIES = ("t1", "t1ce", "t2", "flair")
RULE = "if center_failed: relative_volume_changes = clip(old_relative_volume_changes, 0.0, 1.0)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scalar(value):
    return value.item() if isinstance(value, np.ndarray) and value.ndim == 0 else value


def replace_atomic(path: Path, values: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    np.savez_compressed(tmp, **values)
    # np.savez_compressed appends .npz when the suffix is not already .npz.
    written = Path(str(tmp) + ".npz") if not tmp.exists() else tmp
    os.replace(written, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="replace an incomplete build directory only")
    args = ap.parse_args()
    final = HOTFIX / "bundle"
    build = HOTFIX / "bundle.build"
    audit_path = HOTFIX / "audit.json"
    lock_path = HOTFIX / "HOTFIX_LOCK.json"
    if final.exists():
        raise SystemExit(f"refusing to overwrite existing immutable bundle: {final}")
    if build.exists():
        if not args.force:
            raise SystemExit(f"incomplete build exists: {build}; inspect it or rerun with --force")
        shutil.rmtree(build)
    build.mkdir(parents=True)

    source_lock = json.loads((ROOT / "runs/production/source_lock.json").read_text())
    pairs = (("train", ROOT / "runs/candidates/prod_lora_train_stab", ROOT / "runs/candidates/prod_lora_train"),
             ("val", ROOT / "runs/candidates/prod_lora_val_stab", ROOT / "runs/candidates/prod_lora_val"))
    audits: list[dict] = []
    total = center_failed_count = changed = unchanged = 0

    for split, raw_root, cand_root in pairs:
        if not raw_root.is_dir() or not cand_root.is_dir():
            raise FileNotFoundError(f"missing Stage-03/02 roots for {split}")
        for raw in sorted(raw_root.glob("BraTS*/p*.npz")):
            total += 1
            rel = raw.relative_to(raw_root)
            dest = build / split / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Read only scalar flags first.  The overwhelming majority of packets
            # are immutable symlinks, so their large voxel arrays are never read.
            with np.load(raw, allow_pickle=False) as probe:
                failed_modalities = [m for m in MODALITIES
                                     if bool(scalar(probe[f"{m}_center_failed"]))]
            if not failed_modalities:
                os.symlink(raw.resolve(), dest)
                unchanged += 1
                continue

            raw_hash = sha256(raw)
            with np.load(raw, allow_pickle=False) as z:
                values = {k: z[k].copy() for k in z.files}
            repaired_modalities = []
            for modality in failed_modalities:
                old = np.asarray(values[f"{modality}_relative_volume_changes"], dtype=np.float32)
                if old.shape != (6,) or not np.isfinite(old).all():
                    raise ValueError(f"invalid raw relative volumes: {raw} {modality}")
                center_failed_count += 1
                new = np.clip(old, 0.0, 1.0).astype(np.float32)
                values[f"{modality}_relative_volume_changes"] = new
                repaired_modalities.append((modality, old, new))

            replace_atomic(dest, values)
            after_hash = sha256(dest)
            changed += 1
            with np.load(dest, allow_pickle=False) as repaired:
                # Identity and candidate binding must survive byte rewriting.
                for key in ("candidate_sha256", "bank_index", "ijk", "artifact_identity"):
                    if key not in repaired:
                        raise AssertionError(f"missing identity field {key}: {dest}")
                for modality, old, new in repaired_modalities:
                    observed = np.asarray(repaired[f"{modality}_relative_volume_changes"], dtype=np.float32)
                    if not np.array_equal(observed, new) or not np.isfinite(observed).all() or not ((0 <= observed) & (observed <= 1)).all():
                        raise AssertionError(f"bad repaired values: {dest} {modality}")
                    audits.append({
                        "case_id": raw.parent.name,
                        "point_index": int(scalar(repaired["bank_index"])),
                        "modality": modality,
                        "center_failed": True,
                        "old_relative_volume_changes": old.astype(float).tolist(),
                        "repaired_relative_volume_changes": observed.astype(float).tolist(),
                        "sha256_before": raw_hash,
                        "sha256_after": after_hash,
                        "repair_rule": RULE,
                    })

    expected_total = 2 * (876 + 125)
    if total != expected_total:
        raise AssertionError(f"stability packet count {total}, expected {expected_total}")
    if changed != len({(a['case_id'], a['point_index']) for a in audits}):
        raise AssertionError("changed-packet/audit mismatch")
    if center_failed_count != len(audits):
        raise AssertionError("center_failed/audit mismatch")

    audit_path.write_text(json.dumps(audits, indent=2, sort_keys=True) + "\n")
    lock = {
        "hotfix_id": "center_failed_v1",
        "repair_rule": RULE,
        "script_sha256": sha256(Path(__file__).resolve()),
        "source_sha256": source_lock["source_sha256"],
        "raw_input_roots": {s: str(raw) for s, raw, _ in pairs},
        "candidate_roots": {s: str(cand) for s, _, cand in pairs},
        "packet_count": total,
        "center_failed_modality_cases": center_failed_count,
        "changed_packets": changed,
        "unchanged_symlinked_packets": unchanged,
        "audit_sha256": sha256(audit_path),
        "bundle_sha256_note": "Per-packet SHA-256 values are recorded for all changed packets in audit.json; unchanged packets are immutable symlinks to raw Stage-03 files.",
        "upstream_raw_artifacts_modified": False,
        "candidate_artifacts_modified": False,
        "source_tree_modified": False,
    }
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    os.replace(build, final)
    print(json.dumps({"packet_count": total, "center_failed_modality_cases": center_failed_count,
                      "changed_packets": changed, "unchanged_symlinked_packets": unchanged,
                      "bundle": str(final), "audit": str(audit_path), "lock": str(lock_path)}, sort_keys=True))


if __name__ == "__main__":
    main()

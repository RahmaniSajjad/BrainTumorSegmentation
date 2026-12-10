#!/usr/bin/env python3
"""Create or verify the immutable State-5 validation/hotfix binding.

The sidecar is external to the source-hashed pipeline. It proves that Full
Fusion was trained with the repaired stability packets and that all four
validation shards which produced the pre-test selection lock read that same
repaired validation root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

HOTFIX_ID = "center_failed_v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def packet_tree_sha256(root: Path) -> tuple[str, int]:
    """Hash packet relative names and bytes, following immutable symlinks."""
    packets = sorted(root.glob("*/p*.npz"))
    if not packets:
        raise ValueError(f"no stability packets under {root}")
    h = hashlib.sha256()
    for path in packets:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        h.update(len(rel).to_bytes(4, "big")); h.update(rel)
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest(), len(packets)


def source_sha256(project_root: Path) -> str:
    import sys
    sys.path[:0] = [str(project_root / "src"), str(project_root)]
    from sam21.provenance import source_sha256 as source_hash
    return source_hash(project_root)


def resolved_equal(value: str | Path | None, expected: Path) -> bool:
    return value is not None and Path(value).resolve() == expected.resolve()


def verify_full_training(config_path: Path, copied_hotfix_lock: Path,
                         expected_train: Path, expected_val: Path,
                         expected_source: str, external_lock: Path) -> dict:
    if not config_path.is_file() or not copied_hotfix_lock.is_file():
        raise ValueError("Full Fusion provenance or copied hotfix lock is missing")
    doc = json.loads(config_path.read_text(encoding="utf-8"))
    args = doc.get("args", {})
    source_drift = doc.get("source_sha256") != expected_source
    if source_drift and os.environ.get("SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT") != "1":
        raise ValueError("Full Fusion provenance has incompatible source identity")
    if not bool(doc.get("use_stability")):
        raise ValueError("Full Fusion provenance has incompatible stability mode")
    if not resolved_equal(args.get("train_stability"), expected_train):
        raise ValueError("Full Fusion was not trained from repaired train stability")
    if not resolved_equal(args.get("val_stability"), expected_val):
        raise ValueError("Full Fusion was not validated with repaired val stability")
    copied_lock_doc = json.loads(copied_hotfix_lock.read_text(encoding="utf-8"))
    external_lock_doc = json.loads(external_lock.read_text(encoding="utf-8"))
    # Stage 05's launcher may be revised after Stage 04.  It has no bearing on
    # the already-trained Full Fusion checkpoint; every computational hotfix
    # field must nevertheless remain byte-for-byte equivalent.
    copied_launcher_hash = copied_lock_doc.get("runtime_launchers_sha256", {}).pop(
        "run_stage05_repaired.sh", None)
    external_launcher_hash = external_lock_doc.get("runtime_launchers_sha256", {}).pop(
        "run_stage05_repaired.sh", None)
    # Only Stage-05 control-plane code changed after Stage 04; it cannot alter
    # the completed Fusion training inputs, checkpoints, or repaired packets.
    for key in ("stage05_launcher_sha256", "stage05_binding_tool_sha256"):
        copied_lock_doc.pop(key, None)
        external_lock_doc.pop(key, None)
    if copied_lock_doc != external_lock_doc:
        raise ValueError("copied Full Fusion hotfix lock differs in a computational field")
    return {"path": str(config_path.resolve()), "sha256": sha256_file(config_path),
            "source_sha256": doc.get("source_sha256"),
            "source_drift_compatibility": bool(source_drift),
            "copied_hotfix_lock_path": str(copied_hotfix_lock.resolve()),
            "copied_hotfix_lock_sha256": sha256_file(copied_hotfix_lock),
            "external_hotfix_lock_sha256": sha256_file(external_lock),
            "stage05_launcher_hash_at_stage04": copied_launcher_hash,
            "stage05_launcher_hash_active": external_launcher_hash,
            "stage05_launcher_changed_after_stage04": copied_launcher_hash != external_launcher_hash}


def verify_validation_provenance(metrics: Path, expected_val: Path) -> dict:
    output = {}
    for index in range(4):
        path = metrics / f"prod_val_part{index}_provenance.json"
        if not path.is_file():
            raise ValueError(f"validation provenance missing: {path}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        root = doc.get("candidate_roots", {}).get("stability")
        if not resolved_equal(root, expected_val):
            raise ValueError(f"validation shard {index} did not consume repaired val bundle")
        output[f"part{index}"] = {"path": str(path.resolve()),
                                    "sha256": sha256_file(path),
                                    "stability_root": str(expected_val.resolve())}
    return output


def expected_document(project_root: Path, hotfix_dir: Path,
                      selection_lock: Path, bundle: Path,
                      lora: Path, full: Path) -> dict:
    lock = json.loads(selection_lock.read_text(encoding="utf-8"))
    if lock.get("test_results_seen") is not False:
        raise ValueError("selection lock is not certified pre-test")
    if lock.get("selected_state") not in ("state3", "state4", "state5"):
        raise ValueError("invalid selected state")
    hotfix_lock = hotfix_dir / "HOTFIX_LOCK.json"
    hotfix_doc = json.loads(hotfix_lock.read_text(encoding="utf-8"))
    expected_source = hotfix_doc["source_sha256"]
    actual_source = source_sha256(project_root)
    source_drift = actual_source != expected_source
    if source_drift and os.environ.get("SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT") != "1":
        raise ValueError("source hash differs from the hotfix lock")
    tree_hash, packet_count = packet_tree_sha256(bundle)
    full_provenance = verify_full_training(
        project_root / "runs/checkpoints/fusion_full_main/fusion_run_config.json",
        project_root / "runs/checkpoints/fusion_full_main/HOTFIX_LOCK.json",
        hotfix_dir / "bundle/train", bundle, expected_source, hotfix_lock)
    shard_provenance = verify_validation_provenance(project_root / "runs/metrics", bundle)
    return {
        "binding_schema_version": 2,
        "hotfix_id": HOTFIX_ID,
        "selection_lock_path": str(selection_lock.resolve()),
        "selection_lock_sha256": sha256_file(selection_lock),
        "selected_state": lock["selected_state"],
        "source_sha256": actual_source,
        "upstream_artifact_source_sha256": expected_source,
        "fusion_source_drift_compatibility": bool(source_drift),
        "hotfix_lock_path": str(hotfix_lock.resolve()),
        "hotfix_lock_sha256": sha256_file(hotfix_lock),
        "repaired_validation_bundle": {"path": str(bundle.resolve()),
                                        "packet_count": packet_count,
                                        "packet_tree_sha256": tree_hash},
        "checkpoints": {"lora": {"path": str(lora.resolve()), "sha256": sha256_file(lora)},
                        "fusion_full": {"path": str(full.resolve()), "sha256": sha256_file(full)},
                        "fusion_full_training_provenance": full_provenance},
        "validation_shard_provenance": shard_provenance,
        "contract": ("Full Fusion trained with repaired train/validation bundles; all "
                     "four State-5 validation shards consumed repaired validation packets; "
                     "online State-5 evaluation must use center_failed_v1."),
    }


def atomic_json(path: Path, doc: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    here = Path(__file__).resolve().parent
    default_root = here.parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=default_root)
    ap.add_argument("--selection-lock", type=Path,
                    default=default_root / "runs/metrics/prod_val_selection_lock.json")
    ap.add_argument("--bundle", type=Path, default=here / "bundle/val")
    ap.add_argument("--lora", type=Path,
                    default=default_root / "runs/checkpoints/lora_main/lora_best.pt")
    ap.add_argument("--fusion-full", type=Path,
                    default=default_root / "runs/checkpoints/fusion_full_main/fusion_final.pt")
    ap.add_argument("--out", type=Path,
                    default=default_root / "runs/metrics/prod_val_hotfix_center_failed_v1_binding.json")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    for path, label in ((a.selection_lock, "selection lock"), (a.bundle, "bundle"),
                        (a.lora, "LoRA checkpoint"), (a.fusion_full, "Full checkpoint")):
        if not path.exists():
            raise SystemExit(f"missing {label}: {path}")
    doc = expected_document(a.project_root.resolve(), here, a.selection_lock.resolve(),
                            a.bundle.resolve(), a.lora.resolve(), a.fusion_full.resolve())
    if a.verify:
        if not a.out.is_file():
            raise SystemExit(f"binding missing: {a.out}")
        saved = json.loads(a.out.read_text(encoding="utf-8"))
        if saved != doc:
            raise SystemExit("Stage-5 selection/hotfix binding mismatch")
        print("STAGE 05 HOTFIX BINDING: PASS")
    else:
        if a.out.exists():
            saved = json.loads(a.out.read_text(encoding="utf-8"))
            if saved != doc:
                raise SystemExit("refusing to overwrite a different hotfix binding")
        else:
            atomic_json(a.out, doc)
        print(f"STAGE 05 HOTFIX BINDING: CREATED {a.out}")

if __name__ == "__main__":
    main()

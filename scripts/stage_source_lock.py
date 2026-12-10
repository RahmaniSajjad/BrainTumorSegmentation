#!/usr/bin/env python3
"""Create or verify the immutable source/data identity for production stages.

Stage 00 computes SHA-256 for every NIfTI volume used by the locked BraTS
manifest and writes an immutable inventory beside ``source_lock.json``.  Later
stages deliberately do not reread all volumes: they fail closed when the
inventory, file set, resolved path, device/inode, size, or mtime changes.  A
full byte-for-byte audit remains available via ``--verify-data-content``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paths import BRATS_ROOT, MANIFEST_DIR, MODALITIES, SAM21_CKPT  # noqa: E402
from sam21.provenance import iter_source_files, local_sam2_identity, source_sha256  # noqa: E402

LOCK = ROOT / "runs" / "production" / "source_lock.json"
INVENTORY = ROOT / "runs" / "production" / "brats_nifti_inventory_v1.json"
SAM2_BUNDLE = ROOT / "runs" / "production" / "sam2_local_source_v1.zip"
INVENTORY_SCHEMA_VERSION = 1
REQUIRED_SUFFIXES = tuple(MODALITIES) + ("seg",)


def digest(path: Path) -> str:
    """Return SHA-256 over exact on-disk bytes without following a symlink."""
    if path.is_symlink():
        raise ValueError(f"refusing symlinked locked input: {path}")
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _write_sam2_bundle() -> dict:
    """Archive exactly the editable SAM2 source/configuration used at runtime.

    The archive deliberately omits VCS metadata, bytecode, downloaded weights
    and generated files.  Its hash and the hash of the live checkout are both
    sealed, so a local patch cannot silently change a production continuation.
    """
    identity = local_sam2_identity(ROOT)
    checkout = Path(identity["path"])
    if SAM2_BUNDLE.exists():
        raise ValueError("local SAM2 source bundle already exists; refusing overwrite")
    SAM2_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SAM2_BUNDLE.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for path in iter_source_files(checkout):
            rel = path.relative_to(checkout).as_posix()
            info = zipfile.ZipInfo(f"sam2_repo/{rel}")
            # Fixed metadata makes the bundle byte-identical for an identical tree.
            info.date_time = (1980, 1, 1, 0, 0, 0)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    os.replace(tmp, SAM2_BUNDLE)
    identity["bundle_path"] = str(SAM2_BUNDLE.resolve())
    identity["bundle_sha256"] = digest(SAM2_BUNDLE)
    return identity


def _sam2_bundle_identity(*, initialize: bool) -> dict:
    current = local_sam2_identity(ROOT)
    if initialize:
        return _write_sam2_bundle()
    if SAM2_BUNDLE.is_symlink() or not SAM2_BUNDLE.is_file():
        raise ValueError("sealed local SAM2 source bundle is absent; rerun stage 00")
    current["bundle_path"] = str(SAM2_BUNDLE.resolve())
    current["bundle_sha256"] = digest(SAM2_BUNDLE)
    return current


def _load_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except Exception as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return value


def _manifest_cases() -> list[str]:
    manifest_path = Path(MANIFEST_DIR) / "manifest_v1.json"
    manifest = _load_json(manifest_path)
    split = manifest.get("split")
    if not isinstance(split, dict) or set(split) != {"train", "val", "test"}:
        raise ValueError("manifest has no exact train/val/test split")
    cases = []
    for name in ("train", "val", "test"):
        values = split[name]
        if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
            raise ValueError(f"manifest split {name} is malformed")
        cases.extend(values)
    expected = int(manifest.get("n_cases", -1))
    if len(cases) != expected or len(set(cases)) != expected:
        raise ValueError("manifest case coverage is not unique and complete")
    if any(not case.startswith("BraTS2021_") or "/" in case or "\\" in case
           for case in cases):
        raise ValueError("manifest contains unsafe BraTS case identifier")
    return sorted(cases)


def _locked_file(root: Path, case: str, suffix: str) -> Path:
    path = root / case / f"{case}_{suffix}.nii.gz"
    # Never permit a manifest-controlled relative path to leave BRATS_ROOT.
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"locked data path escapes BraTS root: {path}") from exc
    return path


def _file_record(root: Path, case: str, suffix: str, *, with_digest: bool) -> dict:
    path = _locked_file(root, case, suffix)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or symlinked BraTS NIfTI: {path}")
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"BraTS NIfTI resolves outside data root: {path}") from exc
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"BraTS input is not a regular file: {path}")
    record = {
        "case": case,
        "kind": suffix,
        "relative_path": relative.as_posix(),
        # Metadata gives inexpensive fail-closed verification in later stages.
        "st_dev": int(st.st_dev),
        "st_ino": int(st.st_ino),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
    }
    if with_digest:
        record["sha256"] = digest(path)
    return record


def build_data_inventory() -> dict:
    """Hash all NIfTIs consumed by the immutable 1251-case manifest once."""
    root = Path(BRATS_ROOT)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"BraTS root is missing or symlinked: {root}")
    files = [_file_record(root, case, suffix, with_digest=True)
             for case in _manifest_cases() for suffix in REQUIRED_SUFFIXES]
    inventory = {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "algorithm": "sha256",
        "brats_root": str(root.resolve()),
        "required_kinds": list(REQUIRED_SUFFIXES),
        "n_cases": len(_manifest_cases()),
        "n_files": len(files),
        "files": files,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return inventory


def _inventory_expected_keys(cases: list[str]) -> list[tuple[str, str]]:
    return [(case, suffix) for case in cases for suffix in REQUIRED_SUFFIXES]


def verify_data_inventory(*, content: bool = False) -> dict:
    """Verify the sealed inventory and current data tree.

    ``content=False`` is the normal fast production-stage check.  It rejects
    any inventory/file-set/path/stat drift.  ``content=True`` additionally
    rehashes every volume and is intended for an explicit deep audit.
    """
    if not INVENTORY.is_file():
        raise ValueError("BraTS NIfTI inventory is absent; rerun stage 00")
    inventory = _load_json(INVENTORY)
    if int(inventory.get("schema_version", -1)) != INVENTORY_SCHEMA_VERSION or \
            inventory.get("algorithm") != "sha256":
        raise ValueError("unsupported BraTS NIfTI inventory schema")
    root = Path(BRATS_ROOT)
    if root.is_symlink() or not root.is_dir() or \
            inventory.get("brats_root") != str(root.resolve()):
        raise ValueError("BraTS root differs from sealed inventory")
    cases = _manifest_cases()
    expected = _inventory_expected_keys(cases)
    records = inventory.get("files")
    if not isinstance(records, list) or len(records) != len(expected) or \
            int(inventory.get("n_cases", -1)) != len(cases) or \
            int(inventory.get("n_files", -1)) != len(expected) or \
            inventory.get("required_kinds") != list(REQUIRED_SUFFIXES):
        raise ValueError("BraTS inventory coverage/schema mismatch")
    index: dict[tuple[str, str], dict] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("BraTS inventory has non-object file record")
        key = (record.get("case"), record.get("kind"))
        if key in index or key not in expected:
            raise ValueError("BraTS inventory has duplicate or unexpected file")
        required = {"relative_path", "st_dev", "st_ino", "size_bytes", "mtime_ns", "ctime_ns", "sha256"}
        if not required <= set(record) or not isinstance(record["sha256"], str) or \
                len(record["sha256"]) != 64:
            raise ValueError("BraTS inventory file record is incomplete")
        index[key] = record
    if set(index) != set(expected):
        raise ValueError("BraTS inventory is missing expected NIfTI files")
    for case, suffix in expected:
        saved = index[(case, suffix)]
        current = _file_record(root, case, suffix, with_digest=content)
        if current["relative_path"] != saved["relative_path"] or any(
                current[key] != saved[key]
                for key in ("st_dev", "st_ino", "size_bytes", "mtime_ns", "ctime_ns")):
            raise ValueError(f"BraTS NIfTI changed after source lock: {current['relative_path']}")
        if content and current["sha256"] != saved["sha256"]:
            raise ValueError(f"BraTS NIfTI SHA-256 mismatch: {current['relative_path']}")
    return inventory


def ensure_data_inventory(*, initialize: bool) -> dict:
    if initialize:
        if INVENTORY.exists():
            raise ValueError(
                "BraTS NIfTI inventory already exists; refusing to overwrite sealed data identity")
        inventory = build_data_inventory()
        atomic(INVENTORY, inventory)
        # Re-open and verify the exact atomic artifact before it can be locked.
        return verify_data_inventory(content=False)
    return verify_data_inventory(content=False)


def identity(*, initialize_inventory: bool = False, initialize_sam2_bundle: bool = False) -> dict:
    paths = {
        "manifest": Path(MANIFEST_DIR) / "manifest_v1.json",
        "points_train": Path(MANIFEST_DIR) / "points_train.json",
        "points_val": Path(MANIFEST_DIR) / "points_val.json",
        "points_test": Path(MANIFEST_DIR) / "points_test.json",
        "sam21_base_checkpoint": Path(SAM21_CKPT),
    }
    missing = [str(path) for path in paths.values() if not path.is_file() or path.is_symlink()]
    if missing:
        raise ValueError("missing or symlinked locked input(s): " + ", ".join(missing))
    ensure_data_inventory(initialize=initialize_inventory)
    sam2_identity = _sam2_bundle_identity(initialize=initialize_sam2_bundle)
    return {
        "source_sha256": source_sha256(ROOT),
        "sam21_local_source": sam2_identity,
        "inputs": {name: {"path": str(path.resolve()), "sha256": digest(path)}
                   for name, path in paths.items()},
        "brats_nifti_inventory": {
            "path": str(INVENTORY.resolve()),
            "sha256": digest(INVENTORY),
            "schema_version": INVENTORY_SCHEMA_VERSION,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--verify-data-content", action="store_true",
                        help="rehash every sealed BraTS NIfTI (explicit deep audit)")
    parser.add_argument("--provenance",
                        help="also require this runtime record to use the locked source")
    args = parser.parse_args()
    try:
        if args.initialize and not LOCK.exists():
            current = identity(initialize_inventory=True, initialize_sam2_bundle=True)
            current["created_at_utc"] = datetime.now(timezone.utc).isoformat()
            atomic(LOCK, current)
            print(f"SOURCE LOCK CREATED: {LOCK}")
            return
        if not LOCK.is_file():
            raise ValueError("production source lock is absent; run stage 00 first")
        current = identity()
        with LOCK.open(encoding="utf-8") as handle:
            saved = json.load(handle)
        comparable = {key: saved.get(key) for key in
                      ("source_sha256", "sam21_local_source", "inputs", "brats_nifti_inventory")}
        if comparable != current:
            raise ValueError(
                "production source/data identity changed after stage 00; do not mix artifacts")
        if args.verify_data_content:
            verify_data_inventory(content=True)
            print("BRATS NIFTI CONTENT AUDIT PASS")
        if args.provenance:
            provenance_path = Path(args.provenance)
            if not provenance_path.is_file():
                raise ValueError(f"resume provenance is absent: {provenance_path}")
            with provenance_path.open(encoding="utf-8") as handle:
                provenance = json.load(handle)
            if provenance.get("source_sha256") != current["source_sha256"]:
                raise ValueError("resume artifact was created by a different source tree")
        print(f"SOURCE LOCK PASS: {current['source_sha256']}")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()

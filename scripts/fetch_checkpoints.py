#!/usr/bin/env python3
"""Verify the checkpoint archive against artifacts/checkpoints/CHECKPOINT_MANIFEST.json.

    python3 scripts/fetch_checkpoints.py --verify-only
    python3 scripts/fetch_checkpoints.py --root /path/to/checkpoints
    CHECKPOINT_ARCHIVE=/path/to/checkpoints.zip python3 scripts/fetch_checkpoints.py

The script never downloads anything by itself. If CHECKPOINT_ARCHIVE is set and
the checkpoints are missing, it unpacks the archive next to the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "artifacts" / "checkpoints" / "CHECKPOINT_MANIFEST.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entries(manifest: dict) -> list[dict]:
    found = []
    for key in ("base_model", "adapted_sam", "fusion_state4", "fusion_state5"):
        if key in manifest:
            found.append(manifest[key])
    for key in ("resume_states", "fusion_best_copies", "fusion_resume_states"):
        found.extend(manifest.get(key, []))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("BTS_CHECKPOINT_ROOT", str(REPO / "checkpoints")))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)

    manifest = json.loads(MANIFEST.read_text())
    if not args.verify_only:
        archive = os.environ.get("CHECKPOINT_ARCHIVE")
        if archive and not any((root / e["file"]).exists() for e in entries(manifest)):
            print(f"unpacking {archive} -> {root}")
            root.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(root)

    missing, optional_missing, bad, ok = [], [], [], 0
    for entry in entries(manifest):
        path = root / entry["file"]
        required = entry.get("required", True)
        if not path.exists():
            (missing if required else optional_missing).append(entry["file"])
            continue
        digest = sha256(path)
        if digest != entry["sha256"]:
            bad.append((entry["file"], entry["sha256"], digest, required))
        else:
            ok += 1

    print(f"{ok} checkpoint(s) verified, {len(missing)} required missing, "
          f"{len(optional_missing)} optional missing, {len(bad)} mismatched")
    for name in missing:
        print(f"MISSING (required)  {name}")
    for name in optional_missing:
        print(f"missing (optional)  {name}")
    for name, expected, actual, required in bad:
        label = "MISMATCH (required)" if required else "mismatch (optional)"
        print(f"{label} {name}\n  expected {expected}\n  found    {actual}")

    if missing or any(item[3] for item in bad):
        print("\nThe required weights are not stored in Git; "
              "see artifacts/checkpoints/README.md.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

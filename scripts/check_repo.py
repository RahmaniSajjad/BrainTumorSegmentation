#!/usr/bin/env python3
"""Audit the repository before a commit or a release.

Checks:

* no patient identifiers in tracked text files;
* no model weights, DICOM or NIfTI volumes;
* no single file above the Git hosting limit (default 50 MB);
* no absolute workspace paths in the code and documentation;
* the required release files are present;
* no private-case data path is present.

    python3 scripts/check_repo.py
    python3 scripts/check_repo.py --strict   # warnings fail too
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Optional private blocklist.  Do NOT put patient identifiers in this file:
# the file is public.  Set BTS_PHI_BLOCKLIST to a comma-separated list in your
# shell (or a private CI secret) when you need a targeted scan, for example
#   export BTS_PHI_BLOCKLIST="LASTNAME,FIRSTNAME,HOSPITAL_ID"
FORBIDDEN = [item.strip() for item in os.environ.get("BTS_PHI_BLOCKLIST", "").split(",")
             if item.strip()]

# Structural markers that must never be committed, independent of any name.
FORBIDDEN_PATHS = [
    "sub-01_click.html",
    "sub-01_biopsy-labels.json",
]

# Absolute paths from the machine that produced the results. They are allowed
# only inside artifacts that are historical evidence, never in runnable code.
ABSOLUTE = ["/workspace/sajjad", "/home/jovyan", "/home/pardis_ai"]

TEXT_SUFFIXES = {
    ".py", ".sh", ".md", ".yml", ".yaml", ".json", ".cff",
    ".txt", ".cfg", ".toml", ".ini", ".gitignore", ".gitattributes", ".zenodo",
}
SKIP_DIRS = {".git", "env", "runs", "data", "checkpoints", "downloads", "__pycache__"}
BANNED_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".nii", ".nii.gz",
                   ".dcm", ".mha", ".mhd", ".nrrd"}
MAX_BYTES = 50 * 1024 * 1024

REQUIRED = [
    "README.md", "LICENSE", "LICENSE-DOCS.md", "CITATION.cff", "NOTICE",
    "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md",
    "Makefile", "pyproject.toml", ".gitignore", ".zenodo.json",
    "requirements/method.txt", "requirements/preprocessing.txt",

    "artifacts/manifest/manifest_v1.json",
    "artifacts/metrics/prod_test_summary.json",
    "artifacts/production/source_lock.json",
    "scripts/verify_results.py",
    "docs/ARCHITECTURE.md", "docs/REPRODUCIBILITY.md", "docs/RESULTS.md",
    "docs/DATA.md", "docs/ETHICS_AND_PRIVACY.md",
]


def walk() -> list[Path]:
    files = []
    for path in REPO.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def tracked() -> set[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=REPO, check=True,
            capture_output=True, text=True,
        ).stdout
    except Exception:
        return set()
    return {REPO / name for name in out.split("\0") if name}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="warnings are errors")
    args = parser.parse_args()

    files = walk()
    tracked_files = tracked()
    errors: list[str] = []
    warnings: list[str] = []

    for path in files:
        rel = path.relative_to(REPO)
        suffix = "".join(path.suffixes)
        if path.suffix in BANNED_SUFFIXES or suffix in BANNED_SUFFIXES:
            errors.append(f"banned binary: {rel}")
        size = path.stat().st_size
        if size > MAX_BYTES:
            errors.append(f"oversized file ({size / 1e6:.1f} MB): {rel}")

        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {".gitignore", ".gitattributes"}:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if str(rel) != "scripts/check_repo.py":
                for needle in FORBIDDEN:
                    if needle.lower() in text.lower():
                        errors.append(f"forbidden identifier {needle!r} in {rel}")
            for needle in ABSOLUTE:
                if str(rel) in {"scripts/check_repo.py",
                                "private_preprocessing/bts/sanitize_export.py"}:
                    continue
                if needle in text:
                    # Frozen artifacts keep the original absolute paths on purpose.
                    if rel.parts[0] in {"artifacts", "docs"} and needle == "/workspace/sajjad":
                        continue
                    warnings.append(f"absolute path {needle!r} in {rel}")

    for marker in FORBIDDEN_PATHS:
        if (REPO / marker).exists():
            errors.append(f"forbidden path present: {marker}")

    for rel in REQUIRED:
        if not (REPO / rel).exists():
            errors.append(f"missing required file: {rel}")

    print(f"{len(files)} files scanned")
    for warning in sorted(set(warnings)):
        print(f"WARN  {warning}")
    for error in sorted(set(errors)):
        print(f"ERROR {error}")

    if errors or (args.strict and warnings):
        print(f"\n{len(errors)} error(s), {len(set(warnings))} warning(s)")
        return 1
    print(f"\nNo errors. {len(set(warnings))} warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

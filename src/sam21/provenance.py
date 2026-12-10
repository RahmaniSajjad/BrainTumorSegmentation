"""ثبت سبک و قطعی منشأ اجرا بدون وابستگی به Git."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

SOURCE_SUFFIXES = {
    ".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini",
    ".txt", ".md", ".rst", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp",
}
EXCLUDED_PARTS = {".git", "__pycache__", ".pytest_cache"}


def file_sha256(path: str | Path) -> str | None:
    """Hash an immutable input, returning ``None`` only when it is absent."""
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_source_files(root: str | Path) -> list[Path]:
    """Return deterministic executable/source/config files below ``root``.

    VCS metadata and bytecode are deliberately excluded.  The returned set
    includes Python modules and every configuration/source format used by the
    local SAM2 checkout or this repository.
    """
    root = Path(root)
    if not root.exists():
        return []
    files = []
    for path in root.rglob("*"):
        if (not path.is_file() or any(part in EXCLUDED_PARTS for part in path.parts)
                or path.suffix.lower() not in SOURCE_SUFFIXES):
            continue
        files.append(path)
    return sorted(set(files), key=lambda p: p.as_posix())


def tree_sha256(root: str | Path) -> tuple[str, int]:
    """SHA-256 over relative names and bytes of all operational source files."""
    root = Path(root).resolve()
    h = hashlib.sha256()
    files = iter_source_files(root)
    for path in files:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        h.update(len(rel).to_bytes(4, "big"))
        h.update(rel)
        data = path.read_bytes()
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest(), len(files)


def local_sam2_identity(project_root: str | Path) -> dict:
    """Identify the editable SAM2 source actually imported by the project."""
    checkout = Path(project_root).resolve() / "env" / "sam2_repo"
    if checkout.is_symlink() or not checkout.is_dir():
        # Production stages verify the source lock separately and remain
        # fail-closed.  Lightweight tests and documentation builds may run
        # without the GPU checkout when the caller opts in.
        if os.environ.get("SAM_BTS_ALLOW_MISSING_SAM2", "0") == "1":
            return {"status": "unavailable",
                    "reason": f"local SAM2 checkout is missing or symlinked: {checkout}"}
        raise ValueError(f"local SAM2 checkout is missing or symlinked: {checkout}")
    digest, n_files = tree_sha256(checkout)
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except Exception:
        commit = None
    return {
        "path": str(checkout.resolve()),
        "source_tree_sha256": digest,
        "n_source_files": n_files,
        "git_commit": commit,
    }


def source_sha256(project_root: str | Path) -> str:
    """Hash every project-controlled executable source, including local SAM2.

    The private preprocessing snapshot is code-only; private patient data are
    intentionally excluded from the repository and never hashed here.
    """
    root = Path(project_root).resolve()
    h = hashlib.sha256()
    roots = [root / "src", root / "scripts", root / "configs",
             root / "private_preprocessing", root / "env" / "sam2_repo"]
    for base in roots:
        if not base.exists():
            continue
        for path in iter_source_files(base):
            rel = path.relative_to(root).as_posix().encode("utf-8")
            h.update(len(rel).to_bytes(4, "big"))
            h.update(rel)
            data = path.read_bytes()
            h.update(len(data).to_bytes(8, "big"))
            h.update(data)
    return h.hexdigest()


def runtime_record(project_root: str | Path, args=None, extra=None) -> dict:
    # Import locally so this utility remains usable while bootstrapping the
    # project and does not create an import cycle through ``paths``.
    try:
        from paths import SAM21_CKPT, SAM21_CFG
    except Exception:
        SAM21_CKPT, SAM21_CFG = None, None
    try:
        import nibabel
        nibabel_version = nibabel.__version__
    except Exception:
        nibabel_version = None
    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = None
    gpu_names = []
    if torch.cuda.is_available():
        gpu_names = [torch.cuda.get_device_name(i)
                     for i in range(torch.cuda.device_count())]
    rec = {
        "source_sha256": source_sha256(project_root),
        "sam21_local_source": local_sam2_identity(project_root),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "nibabel": nibabel_version,
        "scipy": scipy_version,
        "cuda": torch.version.cuda,
        "gpu_names": gpu_names,
        "sam21_config": SAM21_CFG,
        "sam21_base_checkpoint": SAM21_CKPT,
        "sam21_base_checkpoint_sha256": file_sha256(SAM21_CKPT)
        if SAM21_CKPT else None,
    }
    if args is not None:
        rec["args"] = vars(args) if hasattr(args, "__dict__") else dict(args)
    if extra:
        rec.update(extra)
    return rec


def write_runtime_record(path: str | Path, project_root: str | Path,
                         args=None, extra=None) -> dict:
    rec = runtime_record(project_root, args=args, extra=extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return rec

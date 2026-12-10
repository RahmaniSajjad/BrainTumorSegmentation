"""Opt-in runtime hook for the external centre-failure hotfix.

Python imports this only when the wrapper sets SAM_BTS_CENTER_FAILED_HOTFIX=1
and places this directory on PYTHONPATH.  It never modifies the project
source tree or ordinary stages.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

if os.environ.get("SAM_BTS_CENTER_FAILED_HOTFIX") == "1":
    import sam21.evaluation as _evaluation
    import sam21.provenance as _provenance
    from runtime_adapter import HOTFIX_ID, REPAIR_RULE, apply_center_failed_v1

    _root = Path(__file__).resolve().parent

    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    _original_stability_many = _evaluation.make_stability_many

    def _patched_stability_many(*args, **kwargs):
        bundles, diagnostics = _original_stability_many(*args, **kwargs)
        bundles, diagnostics, _ = apply_center_failed_v1(bundles, diagnostics)
        return bundles, diagnostics

    _evaluation.make_stability_many = _patched_stability_many

    _original_write_runtime_record = _provenance.write_runtime_record

    def _patched_write_runtime_record(path, project_root, args=None, extra=None):
        merged = dict(extra or {})
        merged["center_failed_runtime_hotfix"] = {
            "hotfix_id": HOTFIX_ID,
            "rule": REPAIR_RULE,
            "hotfix_lock_sha256": _sha256(_root / "HOTFIX_LOCK.json"),
            "runtime_adapter_sha256": _sha256(_root / "runtime_adapter.py"),
            "sitecustomize_sha256": _sha256(_root / "sitecustomize.py"),
        }
        return _original_write_runtime_record(path, project_root, args=args,
                                              extra=merged)

    _provenance.write_runtime_record = _patched_write_runtime_record

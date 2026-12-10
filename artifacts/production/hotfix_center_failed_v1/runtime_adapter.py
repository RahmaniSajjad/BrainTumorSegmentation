"""External, hash-locked repair for online State-5 stability packets.

This module is deliberately outside the source-hashed pipeline.  It applies
exactly the deterministic post-lock contract used for offline Stage-03
packets: for a modality whose centre candidate is operationally invalid, the
six relative-volume features are clipped to [0, 1].  No candidate, inference,
or other stability feature is changed.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

HOTFIX_ID = "center_failed_v1"
REPAIR_RULE = ("if center_failed: relative_volume_changes = "
               "clip(old_relative_volume_changes, 0.0, 1.0)")


def apply_center_failed_v1(bundles: list[dict[str, Any]],
                            diagnostics: list[dict[str, Any]]):
    """Repair online stability bundles in place and return them.

    ``diagnostics`` is the authoritative runtime status emitted by SAM's
    operational-failure check. Only a ``center_failed`` modality may change.
    The returned diagnostics retain the raw vector and record the repair, so
    the output provenance can be audited without retaining any prediction.
    """
    if len(bundles) != len(diagnostics):
        raise ValueError("online stability bundles and diagnostics must align")
    changed = 0
    for prompt_index, (bundle, diagnostic) in enumerate(zip(bundles, diagnostics)):
        by_modality = diagnostic.get("modalities")
        if not isinstance(by_modality, dict):
            raise ValueError(f"missing modality diagnostics at prompt {prompt_index}")
        for modality, diag in by_modality.items():
            if modality not in bundle:
                raise ValueError(f"missing {modality} bundle at prompt {prompt_index}")
            old = np.asarray(bundle[modality]["relative_volume_changes"],
                             dtype=np.float32)
            if old.shape != (6,) or not np.isfinite(old).all():
                raise ValueError(
                    f"invalid relative-volume vector at prompt={prompt_index} "
                    f"modality={modality}")
            if bool(diag.get("center_failed", False)):
                repaired = np.clip(old, 0.0, 1.0).astype(np.float32, copy=False)
                bundle[modality]["relative_volume_changes"] = repaired
                diag["center_failed_hotfix_applied"] = True
                diag["raw_relative_volume_changes"] = old.tolist()
                diag["repaired_relative_volume_changes"] = repaired.tolist()
                changed += 1
            else:
                diag["center_failed_hotfix_applied"] = False
    return bundles, diagnostics, changed
